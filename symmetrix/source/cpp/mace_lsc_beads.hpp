#pragma once
// Small, equal-size orthorhombic cells on one CUDA device. Each row only scans
// atoms in its own bead. A skin is a candidate radius, never a potential cutoff.
#include "mace_kokkos.hpp"
#include "mace_lsc_delta64.cuh"
#include <cmath>
#include <numeric>
#include <algorithm>
#include <limits>

class LSCBeadWorkspace {
    template<class T> using View = Kokkos::View<T*>;
    View<double> x, box, edge, r, forces, summaries;
    View<int> types, candidates, available, count, start, ii, jj, jt;
    View<double> reference, refbox;
    std::unique_ptr<lsc_delta64::Delta> fast;
    View<double> fast_pf,fast_en;
    int old_B=0, old_N=0;
    double old_radius=0;
    int rebuilds=0;

    template<class T>
    static void ensure(View<T>& a, size_t n) {
        if (a.size()<n) Kokkos::realloc(a, n + n/16 + 1);
    }
    template<class T>
    static void upload(View<T>& a, const T* p, size_t n) {
        ensure(a,n);
        Kokkos::deep_copy(Kokkos::subview(a,std::make_pair(size_t(0),n)),
            Kokkos::View<const T*,Kokkos::HostSpace,Kokkos::MemoryUnmanaged>(p,n));
    }
    static KOKKOS_INLINE_FUNCTION double displacement(double dx, double L) {
        return dx - L*floor(dx/L + 0.5);
    }
    static KOKKOS_INLINE_FUNCTION double distance2(const View<double>& x,const View<double>& box,int b,int i,int j) {
        double d2=0;
        for(int d=0;d<3;d++){
            double a=displacement(x(3*j+d)-x(3*i+d),box(9*b+4*d));
            d2+=a*a;
        }
        return d2;
    }
public:
    void prepare(int B,int N,double cut,double skin){
        const int M=B*N;
        auto xyz=x, cell=box, orig=reference, h0=refbox;
        bool rebuild=(skin==0 || old_B!=B || old_N!=N || old_radius!=cut+skin);
        if(!rebuild){
            // Lower bound for an excluded pair after a cell change: scale the
            // old radius by the most compressed axis, then allow both atoms
            // to move non-affinely. Periodic wrapping is immaterial.
            int invalid=0;
            Kokkos::parallel_reduce("beads/skin",M,KOKKOS_LAMBDA(int i,int& bad){
                int b=i/N;
                double ratio=1., u2=0.;
                for(int d=0;d<3;d++){
                    double L=cell(9*b+4*d), s=L/h0(9*b+4*d);
                    ratio=s<ratio?s:ratio;
                    double u=displacement(xyz(3*i+d)-s*orig(3*i+d),L);
                    u2+=u*u;
                }
                if(ratio*(cut+skin)-2*sqrt(u2)<=cut+1e-10) ++bad;
            },invalid);
            rebuild=invalid!=0;
        }
        if(!rebuild)return;
        old_B=0;
        ensure(candidates,size_t(M)*N);ensure(available,M);
        auto list=candidates, nc=available;
        const double radius2=(cut+skin)*(cut+skin);
        Kokkos::parallel_for("beads/candidates",M,KOKKOS_LAMBDA(int i){
            int b=i/N, n=0;
            for(int j=b*N;j<(b+1)*N;j++)
                if(i!=j && distance2(xyz,cell,b,i,j)<radius2)list(n++*M+i)=j;
            nc(i)=n;
        });
        Kokkos::deep_copy(reference,x);
        Kokkos::deep_copy(refbox,box);
        old_B=B;old_N=N;old_radius=cut+skin;
        ++rebuilds;
    }
    int filter(int B,int N,double cut,double rmin,const std::vector<int>& node_types) {
        const int M=B*N;
        upload(types,node_types.data(),M);
        ensure(count,M);ensure(start,M+1);
        auto xyz=x,cell=box;
        auto list=candidates,nc=available,nn=count,off=start;
        const double cut2=cut*cut,min2=rmin*rmin;
        int invalid=0;
        Kokkos::parallel_reduce("beads/filter",M,KOKKOS_LAMBDA(int i,int& bad){
            int n=0;
            for(int k=0;k<nc(i);k++){
                double d2=distance2(xyz,cell,i/N,i,list(k*M+i));
                if(!(d2>=min2)) ++bad;
                if(d2<cut2) ++n;
            }
            nn(i)=n;
        },invalid);
        if(invalid)throw std::invalid_argument("Bead separation below model spline range");
        int E=0;
        Kokkos::parallel_scan("beads/offsets",M+1,KOKKOS_LAMBDA(int i,int& e,bool final){
            if(final)off(i)=e;
            if(i<M)e+=nn(i);
        },E);
        if(E<=0)throw std::invalid_argument("Bead graph has no edges");
        ensure(ii,E);ensure(jj,E);ensure(jt,E);ensure(edge,size_t(3)*E);ensure(r,E);
        auto sender=ii,receiver=jj,other=jt,ts=types;
        auto v=edge,rs=r;
        Kokkos::parallel_for("beads/pack",M,KOKKOS_LAMBDA(int i){
            int b=i/N, p=off(i);
            for(int k=0;k<nc(i);k++){
                int j=list(k*M+i);
                double d2=distance2(xyz,cell,b,i,j);
                if(d2>=cut2)continue;
                sender(p)=i;receiver(p)=j;other(p)=ts(j);rs(p)=sqrt(d2);
                for(int d=0;d<3;d++)v(3*p+d)=displacement(xyz(3*j+d)-xyz(3*i+d),cell(9*b+4*d));
                ++p;
            }
        });
        Kokkos::fence();
        return E;
    }
    void use_foundation_delta(const std::string& path,bool capture){
        fast=std::make_unique<lsc_delta64::Delta>(path,capture);
    }
    int captures()const{return fast?fast->captures:0;}
    int rebuild_count()const{return rebuilds;}
    std::map<std::string,LSCCudaArray> compute(MACELSCCuda& model, MACEKokkos<float>* delta,
            int B,int N,const double* pos,const double* cells,
            const std::vector<int>& ltypes,const std::vector<int>& dtypes,double skin,
            double dmin,double spacing,int order,bool many_fft) {
        if(B<1||B>256||N<2||N>1024||int(ltypes.size())!=B*N ||
           !(skin>=0 && std::isfinite(skin)) || (delta && (int(dtypes.size())!=B*N||!(dmin>0))))
            throw std::invalid_argument("Invalid fixed-size bead inputs");
        int M=B*N;
        double cut=delta?std::max(model.r_cut,delta->r_cut):model.r_cut;
        for(int b=0;b<B;b++)for(int d=0;d<9;d++){
            double a=cells[b*9+d];
            if(!std::isfinite(a) || (d%4==0 ? a<=2*(cut+skin) : a!=0))
                throw std::invalid_argument("Bead graph requires orthorhombic boxes wider than twice the list radius");
        }
        for(int i=0;i<M;i++){
            if(ltypes[i]<0 || ltypes[i]>=model.num_elements ||
               (delta && (dtypes[i]<0 || dtypes[i]>=delta->num_elements)))
                throw std::invalid_argument("Unsupported bead species");
            for(int d=0;d<3;d++)if(!std::isfinite(pos[3*i+d]))
                throw std::invalid_argument("Invalid bead positions");
        }
        upload(x,pos,3*M);upload(box,cells,9*B);
        // Reference and input views grow together, including partial batches.
        if(reference.extent(0)!=x.extent(0))Kokkos::realloc(reference,x.extent(0));
        if(refbox.extent(0)!=box.extent(0))Kokkos::realloc(refbox,box.extent(0));
        prepare(B,N,cut,skin);
        int E=filter(B,N,model.r_cut,model.r_min,ltypes);
        std::vector<int> no(B+1),eo(B+1);
        auto offsets=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),start);
        for(int b=0;b<=B;b++){no[b]=b*N;eo[b]=offsets(b*N);}
        auto z=model.compute_batched_mesh({types.data(),size_t(M)},{ii.data(),size_t(E)},
            {jj.data(),size_t(E)},{edge.data(),3*size_t(E)},{x.data(),3*size_t(M)},no,eo,
            {cells,9*size_t(B)},spacing,order,true,many_fft);
        if(delta){
            int nd=filter(B,N,delta->r_cut,dmin,dtypes);
            if(fast){
                if(fast->net.r_cut!=delta->r_cut)throw std::invalid_argument("Delta cutoff mismatch");
                ensure(fast_pf,3*size_t(nd));ensure(fast_en,M);
                fast->run(dtypes,nd,start.data(),jj.data(),edge.data(),r.data(),fast_en.data(),fast_pf.data());
                sum_delta(B,N,nd,fast_pf,fast_en,z);
            }else add_delta(*delta,B,N,nd,z);
        }
        return z;
    }
    void add_delta(MACEKokkos<float>& model,int B,int N,int E,std::map<std::string,LSCCudaArray>& z){
        int M=B*N;
        auto slice=[](auto a,int n){return Kokkos::subview(a,std::make_pair(0,n));};
        model.compute_node_energies_forces(M,slice(types,M),slice(count,M),slice(jj,E),slice(jt,E),
                                           slice(edge,3*E),slice(r,E));
        sum_delta(B,N,E,model.node_forces,model.node_energies,z);
    }
    void sum_delta(int B,int N,int E,View<double> pf,View<double> en,std::map<std::string,LSCCudaArray>& z){
        int M=B*N;
        ensure(forces,3*M);ensure(summaries,10*B);
        auto f=forces,s=summaries,v=edge;
        auto j=jj,i=ii,off=start;
        Kokkos::deep_copy(f,0.);
        Kokkos::parallel_for("beads/delta_forces",E,KOKKOS_LAMBDA(int k){
            for(int d=0;d<3;d++){
                Kokkos::atomic_add(&f(3*j(k)+d),pf(3*k+d));
                Kokkos::atomic_add(&f(3*i(k)+d),-pf(3*k+d));
            }
        });
        using Policy=Kokkos::TeamPolicy<>;
        Kokkos::parallel_for("beads/delta_virial",Policy(10*B,128),
          KOKKOS_LAMBDA(const Policy::member_type& team){
            int slot=team.league_rank(),b=slot/10,d=slot%10;
            int a=d?(d-1)/3:0,c=d?(d-1)%3:0;
            double sum=0;
            int begin=d?off(b*N):b*N,end=d?off((b+1)*N):(b+1)*N;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team,begin,end),[&](int k,double& q){
                q+=d?0.5*(pf(3*k+a)*v(3*k+c)+pf(3*k+c)*v(3*k+a)):en(k);
            },sum);
            Kokkos::single(Kokkos::PerTeam(team),[&](){s(slot)=sum;});
        });
        auto slice=[](auto a,int n){return Kokkos::subview(a,std::make_pair(0,n));};
        auto fh=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),slice(f,3*M));
        auto sh=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),slice(s,10*B));
        auto& ef=std::get<std::vector<double>>(z.at("forces").values);
        auto& ee=std::get<std::vector<double>>(z.at("energies").values);
        auto& ev=std::get<std::vector<double>>(z.at("virials").values);
        for(int k=0;k<3*M;++k)ef[k]+=fh(k);
        for(int b=0;b<B;b++){
            ee[b]+=sh(b*10);
            for(int d=0;d<9;d++)ev[b*9+d]+=sh(b*10+d+1);
        }
    }
};
