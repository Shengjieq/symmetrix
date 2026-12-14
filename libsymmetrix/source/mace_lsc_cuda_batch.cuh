// Multi-configuration extension to LSD 9d9265b. No inter-system edges or fields.
// Included after MACELSCCuda::DeviceData in mace_lsc_cuda.cpp.
namespace {
__global__ void lsc_batch_hook_totals(int batches,const double* energies,
    const double* strains,double* energy,double* strain)
{
    int d=threadIdx.x;
    if(d==0){double s=0;for(int b=0;b<batches;++b)s+=energies[b];*energy=s;}
    if(d<9){double s=0;for(int b=0;b<batches;++b)s+=strains[9*b+d];strain[d]=s;}
}
__global__ void lsc_batch_summary(int nodes,size_t stride,const int* no,const int* eo,
    const double* node_energies,const double* terms,const double* mesh_strains,double* out)
{
    const int b=blockIdx.x,d=blockIdx.y,t=threadIdx.x;
    double s=0;
    if(d==0){
        for(int i=no[b]+t;i<no[b+1];i+=blockDim.x)s+=node_energies[i];
    }else{
        const double* a=terms+size_t(d-1)*stride;
        for(int i=no[b]+t;i<no[b+1];i+=blockDim.x)s+=a[i];
        for(int e=eo[b]+t;e<eo[b+1];e+=blockDim.x)s+=a[nodes+e];
    }
    __shared__ typename cub::BlockReduce<double,256>::TempStorage storage;
    s=cub::BlockReduce<double,256>(storage).Sum(s);
    if(t==0)out[10*b+d]=s+(d==0?0:mesh_strains[9*b+d-1]);
}
}

std::map<std::string,LSCCudaArray> MACELSCCuda::compute_batched_mesh(
    std::span<const int> types,std::span<const int> senders,std::span<const int> receivers,
    std::span<const double> vectors,std::span<const double> positions,
    std::span<const int> no,std::span<const int> eo,std::span<const double> cells,
    double spacing,int order,bool device_graph,bool many_fft)
{
    device->active();
    if(no.size()<2 || no.size()!=eo.size() || cells.size()!=9*(no.size()-1))
        throw std::invalid_argument("LSC batch: inconsistent offsets/cells");
    const int B=int(no.size()-1),N=int(types.size()),E=int(senders.size());
    if(no.front()!=0 || eo.front()!=0 || no.back()!=N || eo.back()!=E ||
       receivers.size()!=senders.size() || vectors.size()!=size_t(3)*E || positions.size()!=size_t(3)*N)
        throw std::invalid_argument("LSC batch: inconsistent graph dimensions");
    if(!lsc_cuda::energy_finite(spacing) || spacing<=0 || order<4 || order>10)
        throw std::invalid_argument("LSC batch: invalid mesh settings");
    std::vector<std::array<double,9>> boxes(B);
    for(int b=0;b<B;++b){
        if(no[b]<0 || no[b+1]<=no[b] || no[b+1]>N || eo[b]<0 || eo[b+1]<eo[b] || eo[b+1]>E)
            throw std::invalid_argument("LSC batch: offsets must bound nonempty systems");
        // The private device graph builder constructs per-bead rows by construction.
        if(!device_graph) for(int e=eo[b];e<eo[b+1];++e)
            if(senders[e]<no[b] || senders[e]>=no[b+1] || receivers[e]<no[b] || receivers[e]>=no[b+1])
                throw std::invalid_argument("LSC batch: inter-system edge rejected");
        std::copy_n(cells.data()+9*b,9,boxes[b].begin());
        for(double x:boxes[b])if(!lsc_cuda::energy_finite(x))
            throw std::invalid_argument("LSC batch: nonfinite cell");
        if(!(lsc_cuda::cell_volume(boxes[b])>0))
            throw std::invalid_argument("LSC batch: nonsingular cells required");
    }
    // Reuse per-system FFT plans; each solve sees only its own density and cell.
    if(spacing!=device->batch_spacing || order!=device->batch_order){
        device->batch_meshes.clear();device->batch_spacing=spacing;device->batch_order=order;
    }
    bool common=many_fft && B>1 && B<=256;
    for(int b=1;b<B && common;++b)
        common=(boxes[b]==boxes[0] && no[b+1]-no[b]==no[1]);
    while(int(device->batch_meshes.size())<(common?1:B))
        device->batch_meshes.push_back(std::make_unique<LSCCudaMesh>(spacing,order));
    auto stream=device->stream;
    auto dno=device->buffer<int>("batch_node_offsets",no.size());
    auto deo=device->buffer<int>("batch_edge_offsets",eo.size());
    auto de=device->buffer<double>("batch_mesh_energies",B);
    auto ds=device->buffer<double>("batch_mesh_strains",9*size_t(B));
    auto summary=device->buffer<double>("batch_summary",10*size_t(B));
    check(cudaMemcpyAsync(dno,no.data(),no.size_bytes(),cudaMemcpyHostToDevice,stream),"copy batch node offsets");
    check(cudaMemcpyAsync(deo,eo.data(),eo.size_bytes(),cudaMemcpyHostToDevice,stream),"copy batch edge offsets");
    auto previous=std::move(device->electrostatics_hook);
    device->electrostatics_hook=[&,de,ds](const LSCCudaElectrostaticsInput& in,
                                       const LSCCudaElectrostaticsOutput& out){
        if(in.num_nodes!=size_t(N))throw std::runtime_error("LSC batch: wrong hook node count");
        if(common){
            auto context=in.context;context.cell=boxes[0];
            context.pbc={true,true,true};context.mode="mixed_periodic";
            device->batch_meshes[0]->evaluate_many(
                {size_t(N),in.positions,in.density,std::move(context),in.stream},
                {de,out.density_gradient,out.position_gradient,ds},B);
        }else for(int b=0;b<B;++b){
            auto context=in.context;context.cell=boxes[b];
            context.pbc={true,true,true};context.mode="mixed_periodic";
            device->batch_meshes[b]->evaluate(
                {size_t(no[b+1]-no[b]),in.positions+3*size_t(no[b]),
                 in.density+4*size_t(no[b]),std::move(context),in.stream},
                {de+b,out.density_gradient+4*size_t(no[b]),
                 out.position_gradient+3*size_t(no[b]),ds+9*b});
        }
        lsc_batch_hook_totals<<<1,32,0,in.stream>>>(B,de,ds,out.energy,out.strain_derivative);
        check(cudaGetLastError(),"reduce independent mesh results");
    };
    try{
        if(device_graph){
            prepare_graph_device(N,E,types.data(),senders.data(),receivers.data(),vectors.data());
            compute_first_layer();
            compute_second_layer();
            compute_readouts();
            evaluate_charges_device(positions.data());
            evaluate_energy(boxes[0],{true,true,true},"mixed_periodic",{});
            evaluate_forces(false);
        }else compute_energy_forces(types,senders,receivers,vectors,positions,boxes[0],
                              {true,true,true},"mixed_periodic",{},false);
        const double* atom_energy=partition_node_energies();
        // Hook strain occupies the last GLOBAL term: exclude it and add each
        // system's own analytic mesh strain instead. No per-atom stress fiction.
        size_t stride=size_t(N)+size_t(E)+1;
        lsc_batch_summary<<<dim3(B,10),256,0,stream>>>(N,stride,dno,deo,atom_energy,
            device->working<double>("force_strain_terms"),ds,summary);
        check(cudaGetLastError(),"reduce per-system energy and strain");
        std::vector<double> values(10*size_t(B));
        check(cudaMemcpyAsync(values.data(),summary,values.size()*sizeof(double),cudaMemcpyDeviceToHost,stream),"read batch summary");
        check(cudaStreamSynchronize(stream),"complete batch summary");
        auto result=download_forces(false);
        LSCCudaArray energies,virials;
        energies.dtype="float64";energies.shape={size_t(B)};energies.values=std::vector<double>(B);
        virials.dtype="float64";virials.shape={size_t(B),3,3};virials.values=std::vector<double>(9*size_t(B));
        auto& ev=std::get<std::vector<double>>(energies.values);
        auto& vv=std::get<std::vector<double>>(virials.values);
        for(int b=0;b<B;++b){
            ev[b]=values[10*b];
            for(int a=0;a<3;++a)for(int d=0;d<3;++d)
                vv[9*b+3*a+d]=-.5*(values[10*b+1+3*a+d]+values[10*b+1+3*d+a]);
        }
        for(double x:ev)if(!lsc_cuda::energy_finite(x))throw std::runtime_error("LSC batch: nonfinite energy");
        for(double x:vv)if(!lsc_cuda::energy_finite(x))throw std::runtime_error("LSC batch: nonfinite virial");
        result.emplace("energies",std::move(energies));result.emplace("virials",std::move(virials));
        device->electrostatics_hook=std::move(previous);
        return result;
    }catch(...){
        device->electrostatics_hook=std::move(previous);
        has_force_results=has_energy_results=has_stress_results=false;
        throw;
    }
}
