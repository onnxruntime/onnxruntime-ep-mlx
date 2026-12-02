#include "onnxruntime_c_api.h"

#ifdef NXRT_RESOURCE_ABI
#include "nxrt_native_arena.h"
int32_t nxrt_mlx_get_native_arena_factory(uint32_t, const NxrtNativeArenaFactory**, char*, size_t);
int32_t nxrt_mlx_import_immutable(void*, const NxrtSourceInfo*, void*, NxrtReleaseOwner, char*, size_t);
#endif
