#pragma once
// Gen-5 scalar correction. Follow the foundation pair's sorting, harmonic
// convention and exact forward/reverse kernels. An index map undoes both
// permutations before the bead-specific reduction.
#include "mace_foundation_cuda.hpp"

namespace lsc_delta64 {
using Net = MACEFoundationCuda<float,false>;
using Sh = Shape<64,0>;
__global__ void count_edges(Graph<float> g,const int* offset){
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n<g.N){int i=g.atom[n];g.count[n]=offset[i+1]-offset[i];}
    if(n==g.N)g.count[n]=0;
}
__global__ void pack(Model<float> m,Graph<float> g,const int* offset,const int* jlist,
                     const double* xyz,const double* radii,int* perm){
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n>=g.N)return;
    int i=g.atom[n], a=g.elem[n], e=g.start[n];
    g.s0[n]=1;
    int* seg=g.seg+n*(m.T+1);
    for(int b=0;b<m.T;b++){
        seg[b]=e;
        int p=m.ordered?a*m.T+b:pair_index(a,b,m.T);
        for(int k=offset[i];k<offset[i+1];k++){
            int j=jlist[k];
            if(g.elem_all[j]!=b)continue;
            double r=radii[k];
            const double* x=xyz+3*k;
            g.geometry[4*e]=float(x[2]/r);g.geometry[4*e+1]=float(x[0]/r);
            g.geometry[4*e+2]=float(x[1]/r);g.geometry[4*e+3]=float(r);
            g.neigh_indices[e]=j;
            g.row_pair[e]=make_int2(g.row_of_atom[j],p);
            perm[e++]=k;
        }
    }
    seg[m.T]=e;
}
__global__ void unpack(Graph<float> g,int E,const int* perm,double* en,double* pf){
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid<g.N)en[g.atom[tid]]=g.node_energies[tid];
    if(tid<E)for(int d=0;d<3;d++)pf[3*perm[tid]+d]=g.edge_forces[3*tid+d];
}
struct Delta {
    Net net;
    std::vector<int> current;
    Buffer<int> perm;
    cudaGraphExec_t graph=nullptr;
    bool capture;
    int captures=0;
    Delta(const std::string& path,bool capture):net(path,"LSC delta: ",true),capture(capture){
        auto m=net.model();
        if(m.A0_splines || m.A1_splines || net.has_zbl || net.num_elements!=2 || net.NB!=64)
            throw std::invalid_argument("Expected unscaled two-species Gen-5 C64 delta with basis 64 and no ZBL");
    }
    ~Delta(){if(graph)cudaGraphExecDestroy(graph);}
    void run(const std::vector<int>& species,int E,const int* offset,const int* neigh,
             const double* v,const double* r,double* en,double* pf) {
        int N=int(species.size());
        auto s=net.stream;
        bool changed=species!=current;
        if(changed || size_t(E)>net.neigh_indices.n){
            if(graph){CHECK(cudaGraphExecDestroy(graph));graph=nullptr;}
            if(changed){
                std::vector<int> indices, rows(N,-1), sorted;
                net.segments.clear();
                for(int t=0;t<net.num_elements;t++){
                    int first=int(indices.size());
                    for(int i=0;i<N;i++)if(species[i]==t){
                        rows[i]=int(indices.size()); indices.push_back(i);sorted.push_back(t);
                    }
                    if(first<int(indices.size()))net.segments.push_back({first,int(indices.size()),t});
                }
                if(int(indices.size())!=N)throw std::invalid_argument("Unknown delta species");
                net.N=net.NR=N;
                net.atom_of_node.upload(indices,s);net.elem.upload(sorted,s);
                net.row_of_atom.upload(rows,s);net.elem_all.upload(species,s);
            }
            net.reserve(E);
            perm.reserve(E);
            current=species;
        }
        auto g=net.graph();auto m=net.model();
        count_edges<<<(N+128)/128,128,0,s>>>(g,offset);
        size_t bytes=net.scan_bytes;
        CHECK(cub::DeviceScan::ExclusiveSum(net.scan_storage.p,bytes,g.count,g.start,N+1,s));
        pack<<<(N+127)/128,128,0,s>>>(m,g,offset,neigh,v,r,perm.p);
        auto kernels=[&](){
            net.compute_first_layer<Sh>(m,g);
            net.compute_second_layer<Sh>(m,g);
            net.compute_readouts<Sh>(m,g);
            net.reverse_second_layer<Sh>(m,g);
            net.reverse_first_layer<Sh>(m,g);
        };
        if(!capture)kernels();
        else {
            if(!graph){
                CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                cudaGraph_t raw=nullptr;
                try { kernels(); }
                catch(...){cudaStreamEndCapture(s,&raw);if(raw)cudaGraphDestroy(raw);throw;}
                CHECK(cudaStreamEndCapture(s,&raw));
                auto rc=cudaGraphInstantiate(&graph,raw,0);
                cudaGraphDestroy(raw);CHECK(rc);
                ++captures;
            }
            CHECK(cudaGraphLaunch(graph,s));
        }
        unpack<<<(std::max(N,E)+255)/256,256,0,s>>>(g,E,perm.p,en,pf);
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(s));
        if(*net.err)throw std::runtime_error("Foundation delta device error");
    }
};
}
#undef CHECK
#undef TENSOR_CORES
