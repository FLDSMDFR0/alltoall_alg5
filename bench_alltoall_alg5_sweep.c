// bench_alltoall_alg5_sweep.c
// Algoritmo 5 (All-to-all con "tunneling") + benchmark y CSV
// Tipo fijo: double (MPI_DOUBLE), bloques iguales (como MPI_Alltoall)
// Compilación: mpicc -O3 -std=c11 -Wall -o bench_alltoall_alg5_sweep bench_alltoall_alg5_sweep.c -lm
// Uso:  mpirun --hostfile hosts_ompi -np <P> --map-by ppr:X:node 
//     ./bench_alltoall_alg5_sweep [reps=40] [m_max=100000] [out.csv] [skips=halving|seven8|const32]
//
// m_max = elementos totales por proceso (se redondea internamente a múltiplo de p)
// CSV: datasize_bytes_per_proc,b_elems_per_block,best_us_alg5,best_us_native

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef enum { SK_HALVING=0, SK_SEVEN8=1, SK_CONST32=2 } skip_mode_t;

static int ceil_log2(int p){ int q=0, t=1; while(t<p){ t<<=1; ++q; } return q; }

static int* build_skips_halving(int p, int* q_out) {
    int q = ceil_log2(p); *q_out = q;
    int *s = (int*)malloc((size_t)(q+1)*sizeof(int));
    if(!s) return NULL;
    s[q] = p;
    for(int k=q-1;k>=0;--k){
        int nxt = s[k+1];
        s[k] = (nxt+1)/2; // ceil(nxt/2)
        if(s[k] < 1) s[k] = 1;
    }
    return s;
}

// s_k = ceil(7/8 * s_{k+1}) hasta llegar a 1
static int* build_skips_seven8(int p, int* q_out){
    int cap = 64, n=0;
    int *tmp = (int*)malloc((size_t)cap*sizeof(int));
    if(!tmp) return NULL;
    // Construir hacia atrás desde p hasta 1
    int cur = p;
    while(cur > 1){
        if(n==cap){ cap*=2; tmp = (int*)realloc(tmp,(size_t)cap*sizeof(int)); }
        tmp[n++] = cur;
        int nxt = (int)ceil((7.0/8.0)*(double)cur);
        if(nxt==cur) nxt = cur-1;
        cur = (nxt>=1)? nxt : 1;
    }
    // incluir 1 y volcar a s[0..q], con s[q]=p
    if(n==cap){ cap*=2; tmp = (int*)realloc(tmp,(size_t)cap*sizeof(int)); }
    tmp[n++] = 1;
    int q = n-1; *q_out = q;
    int *s = (int*)malloc((size_t)(q+1)*sizeof(int));
    if(!s){ free(tmp); return NULL; }
    for(int i=0;i<=q;++i){ s[i] = tmp[q-i]; }
    free(tmp);
    return s;
}

// Diferencia fija: s_{k} = max(1, s_{k+1} - 32)
static int* build_skips_const32(int p, int* q_out){
    int cap=64, n=0;
    int *tmp=(int*)malloc((size_t)cap*sizeof(int));
    if(!tmp) return NULL;
    int cur = p;
    while(cur > 1){
        if(n==cap){ cap*=2; tmp=(int*)realloc(tmp,(size_t)cap*sizeof(int)); }
        tmp[n++] = cur;
        int nxt = cur - 32;
        if(nxt < 1) nxt = 1;
        cur = nxt;
    }
    if(n==cap){ cap*=2; tmp=(int*)realloc(tmp,(size_t)cap*sizeof(int)); }
    tmp[n++] = 1;
    int q=n-1; *q_out=q;
    int *s=(int*)malloc((size_t)(q+1)*sizeof(int)); if(!s){ free(tmp); return NULL; }
    for(int i=0;i<=q;++i) s[i]=tmp[q-i];
    free(tmp);
    return s;
}

static int* build_skips(int p, int* q_out, skip_mode_t mode){
    if(mode==SK_HALVING)  return build_skips_halving(p, q_out);
    if(mode==SK_SEVEN8)   return build_skips_seven8(p, q_out);
    return build_skips_const32(p, q_out);
}

// Helpers para copiar bloques de 'block' doubles
static inline void blk_copy(double* dst, const double* src, int block){
    memcpy(dst, src, (size_t)block*sizeof(double));
}

// Algoritmo 5 (tunneling) para MPI_Alltoall de doubles con bloques iguales
// S: p bloques S[i] (a destino i), R: p bloques R[i] (desde origen i)
static void alltoall_alg5_tunnel_double(const double* S, double* R, int block,
                                        MPI_Comm comm, skip_mode_t mode)
{
    int r,p; MPI_Comm_rank(comm,&r); MPI_Comm_size(comm,&p);
    if(p==1){ blk_copy(R, S, block); return; }

    // Construir skips s_0..s_q con s_q = p
    int q=0;
    int* s = build_skips(p, &q, mode);
    if(!s){ if(r==0) fprintf(stderr,"skips alloc failed\n"); MPI_Abort(comm,1); }

    // Reservas:
    // T y T' deben poder almacenar hasta p bloques en una ronda
    double* T  = (double*)malloc((size_t)p*(size_t)block*sizeof(double));
    double* Tp = (double*)malloc((size_t)p*(size_t)block*sizeof(double));
    if(!T || !Tp){ if(r==0) fprintf(stderr,"T alloc failed\n"); MPI_Abort(comm,1); }

    // Segmentos [l_b, u_b) — como mucho 2^q <= 2p; reservamos p
    int* l = (int*)malloc((size_t)p*sizeof(int));
    int* u = (int*)malloc((size_t)p*sizeof(int));
    if(!l || !u){ if(r==0) fprintf(stderr,"seg alloc failed\n"); MPI_Abort(comm,1); }

    // Inicial: R[r] = S[r]
    blk_copy(R + (size_t)r*block, S + (size_t)r*block, block);

    // Primer segmento cubre [0, p)
    int B = 1, Bn = 1; l[0]=0; u[0]=p;

    // Rondas k = q-1 .. 0
    for(int k=q-1; k>=0; --k){
        int j = 0; // bloques empaquetados en T (conteo de bloques)

        // Pack raíces de subárboles (i = s_k .. s_{k+1}-1) directo desde S
        // l[0]=0 y u[0]=s_{k+1}
        for(int i=s[k]; i<=s[k+1]-1; ++i){
            int idxS = (r + i) % p; // bloque que yo envío al nodo (r+i) mod p
            blk_copy(T + (size_t)j*block, S + (size_t)idxS*block, block);
            ++j;
        }

        // Pack hijos ya existentes desde R
        for(int b=1; b<=B-1; ++b){
            for(int i=l[b] + s[k]; i<=u[b]-1; ++i){
                int idxR = ( (r - i) % p + p ) % p; // bloque recibido desde origen i
                blk_copy(T + (size_t)j*block, R + (size_t)idxR*block, block);
                ++j;
            }
        }

        // Unpack + tunnel desde Tp (recibidos en ronda anterior)
        int jp = 0; // índice sobre Tp
        for(int b=B; b<=Bn-1; ++b){
            int lo = l[b], hi=u[b];
            int mid = lo + s[k];
            if(mid > hi) mid = hi;

            // 1) los primeros (mid - lo) bloques ya son definitivos -> a R
            for(int i=lo; i<=mid-1; ++i){
                int idxR = ( (r - i) % p + p ) % p;
                blk_copy(R + (size_t)idxR*block, Tp + (size_t)jp*block, block);
                ++jp;
            }
            // 2) los restantes (hi - mid) se "tunnelean" a T para la siguiente ronda
            for(int i=mid; i<=hi-1; ++i){
                blk_copy(T + (size_t)j*block, Tp + (size_t)jp*block, block);
                ++j; ++jp;
            }
        }

        // Terminan todos los bloques previos
        B = Bn;

        // Comunicación de esta ronda
        int to   = (r + s[k]) % p;
        int from = ( (r - s[k]) % p + p ) % p;
        MPI_Sendrecv(T,  j*block, MPI_DOUBLE, to,   100+k,
                     Tp, j*block, MPI_DOUBLE, from, 100+k,
                     comm, MPI_STATUS_IGNORE);

        // Split de segmentos para la próxima ronda
        for(int b=0; b<=B-1; ++b){
            if(l[b] + s[k] < u[b]){
                l[Bn] = l[b] + s[k];
                u[Bn] = u[b];
                ++Bn;
                u[b]  = l[b] + s[k];
            }
        }
    }

    // Último desempacado de Tp
    int jp = 0;
    for(int b=B; b<=Bn-1; ++b){
        for(int i=l[b]; i<=u[b]-1; ++i){
            int idxR = ( (r - i) % p + p ) % p;
            blk_copy(R + (size_t)idxR*block, Tp + (size_t)jp*block, block);
            ++jp;
        }
    }

    free(s); free(T); free(Tp); free(l); free(u);
}

/*** Benchmark ***/

static void fill_send(double* S, int p, int block, int rank){
    // cada bloque S[i] tiene patrón único para validar
    for(int i=0;i<p;++i){
        for(int j=0;j<block;++j){
            S[(size_t)i*block + j] = (double)rank*1000000.0 + (double)i*1000.0 + (double)j;
        }
    }
}

static int check_alltoall(const double* R, int p, int block, int rank){
    // R[i] debe venir del proceso i y debe contener su patrón a destino 'rank'
    for(int src=0; src<p; ++src){
        const double* blk = R + (size_t)src*block;
        for(int j=0;j<block;++j){
            double expected = (double)src*1000000.0 + (double)rank*1000.0 + (double)j;
            if(fabs(blk[j]-expected) > 1e-12) return 0;
        }
    }
    return 1;
}

static int* make_sizes(int* n_out, int p, int m_max){
    // genera {1,2,5}×10^k hasta m_max, y redondea cada m a múltiplo de p
    int cap=64, n=0;
    int* arr=(int*)malloc((size_t)cap*sizeof(int));
    for(int k=0;;++k){
        int base=1; for(int t=0;t<k;++t) base*=10;
        int cand[3]={1*base,2*base,5*base};
        for(int j=0;j<3;++j){
            int m = cand[j];
            if(m > m_max){ *n_out=n; return arr; }
            // redondea m a múltiplo de p (>=p) para que block=m/p sea entero
            if(m < p) m = p;
            if(m % p) m += p - (m % p);
            if(n==cap){ cap*=2; arr=(int*)realloc(arr,(size_t)cap*sizeof(int)); }
            arr[n++]=m;
        }
    }
}

static double best_us_alg5(int m, int reps, MPI_Comm comm, skip_mode_t mode){
    int r,p; MPI_Comm_rank(comm,&r); MPI_Comm_size(comm,&p);
    int block = m / p;
    double *S=(double*)malloc((size_t)m*sizeof(double));
    double *R=(double*)malloc((size_t)m*sizeof(double));
    if(!S||!R){ if(r==0)fprintf(stderr,"alloc\n"); MPI_Abort(comm,1); }
    fill_send(S,p,block,r);

    double best=1e300;
    for(int it=0; it<reps; ++it){
        MPI_Barrier(comm);
        double t0=MPI_Wtime();
        alltoall_alg5_tunnel_double(S,R,block,comm,mode);
        double t1=MPI_Wtime();
        double us=(t1-t0)*1e6, worst=0.0;
        MPI_Reduce(&us,&worst,1,MPI_DOUBLE,MPI_MAX,0,comm);
        if(r==0 && worst<best) best=worst;
        // opcional: validar primera vuelta
        if(it==0){
            int ok = check_alltoall(R,p,block,r);
            if(r==0) printf("[check alg5] m=%d -> %s\n", m, ok?"OK":"MISMATCH");
        }
    }
    free(S); free(R);
    MPI_Bcast(&best,1,MPI_DOUBLE,0,comm);
    return best;
}

static double best_us_native(int m, int reps, MPI_Comm comm){
    int r,p; MPI_Comm_rank(comm,&r); MPI_Comm_size(comm,&p);
    int block = m/p;
    double *S=(double*)malloc((size_t)m*sizeof(double));
    double *R=(double*)malloc((size_t)m*sizeof(double));
    if(!S||!R){ if(r==0)fprintf(stderr,"alloc\n"); MPI_Abort(comm,1); }
    fill_send(S,p,block,r);

    double best=1e300;
    for(int it=0; it<reps; ++it){
        MPI_Barrier(comm);
        double t0=MPI_Wtime();
        MPI_Alltoall(S, block, MPI_DOUBLE, R, block, MPI_DOUBLE, comm);
        double t1=MPI_Wtime();
        double us=(t1-t0)*1e6, worst=0.0;
        MPI_Reduce(&us,&worst,1,MPI_DOUBLE,MPI_MAX,0,comm);
        if(r==0 && worst<best) best=worst;
        if(it==0){
            int ok = check_alltoall(R,p,block,r);
            if(r==0) printf("[check native] m=%d -> %s\n", m, ok?"OK":"MISMATCH");
        }
    }
    free(S); free(R);
    MPI_Bcast(&best,1,MPI_DOUBLE,0,comm);
    return best;
}

int main(int argc, char** argv){
    MPI_Init(&argc,&argv);
    int r,p; MPI_Comm_rank(MPI_COMM_WORLD,&r); MPI_Comm_size(MPI_COMM_WORLD,&p);

    int reps  = (argc>=2)? atoi(argv[1]) : 40;
    int m_max = (argc>=3)? atoi(argv[2]) : 100000; // elementos totales/proceso
    const char* outcsv = (argc>=4)? argv[3] : "alltoall_alg5.csv";
    skip_mode_t mode = SK_HALVING;
    if(argc>=5){
        if(strcmp(argv[4],"seven8")==0) mode=SK_SEVEN8;
        else if(strcmp(argv[4],"const32")==0) mode=SK_CONST32;
        else mode=SK_HALVING;
    }
    if(r==0){
        const char* mname = (mode==SK_HALVING? "halving" : (mode==SK_SEVEN8? "seven8" : "const32"));
        printf("Alltoall Alg5 sweep | p=%d, reps=%d, m_max=%d (double), skips=%s\n", p, reps, m_max, mname);
        printf("CSV -> %s\n", outcsv);
        fflush(stdout);
    }

    int ns=0; int* sizes = make_sizes(&ns, p, m_max);
    FILE* fp=NULL; if(r==0){ fp=fopen(outcsv,"w"); if(!fp){ perror("fopen"); MPI_Abort(MPI_COMM_WORLD,1);} fprintf(fp,"datasize_bytes_per_proc,b_elems_per_block,best_us_alg5,best_us_native\n"); }

    for(int i=0;i<ns;++i){
        int m = sizes[i];                // total elems / proc (m múltiplo de p)
        int block = m / p;               // elems por bloque
        double t_alg5 = best_us_alg5(m, reps, MPI_COMM_WORLD, mode);
        double t_nat  = best_us_native(m, reps, MPI_COMM_WORLD);
        if(r==0){
            double bytes = (double)m * sizeof(double); // por proceso
            fprintf(fp, "%.0f,%d,%.6f,%.6f\n", bytes, block, t_alg5, t_nat);
            fflush(fp);
            printf("m=%d (block=%d) -> alg5=%.2fus native=%.2fus\n", m, block, t_alg5, t_nat);
        }
    }

    if(r==0) fclose(fp);
    free(sizes);
    MPI_Finalize();
    return 0;
}
