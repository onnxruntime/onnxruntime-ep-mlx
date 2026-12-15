#include "onnxruntime_c_api.h"

#ifdef NXRT_RESOURCE_ABI
#include "nxrt_native_arena.h"
#include "nxrt_input_backing.h"
#if NXRT_INPUT_BACKING_API_VERSION != 2
#error "MLX original-input completion requires nxrt input backing SDK v2; rebuild with the matching current nxrt EP headers"
#endif
int32_t nxrt_mlx_get_native_arena_factory(uint32_t, const NxrtNativeArenaFactory**, char*, size_t);
int32_t nxrt_mlx_import_input(void*, const NxrtInputBackingInfo*, void*, NxrtReleaseOwner, char*, size_t);
int32_t nxrt_mlx_import_immutable(void*, const NxrtSourceInfo*, void*, NxrtReleaseOwner, char*, size_t);
#endif
