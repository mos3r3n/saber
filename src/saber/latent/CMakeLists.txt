# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

if( Torch_FOUND )
    list( APPEND latent_src_files_list
    LatentDecoder.h
    LatentDecoder.cc
    MeshDecoder.h
    MeshDecoder.cc
    )
endif()

set( latent_src_files ${latent_src_files_list} PARENT_SCOPE )
