#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cctype>
#include <cstring>

namespace ort_mlx {

// Matches MLX's `is_nax_available()` GPU architecture check.
// Metal reports Apple GPU architectures as strings like "applegpu_g16s" (M4 Pro),
// "applegpu_g17s" (M5 Pro), "applegpu_g17p" (A18), and "applegpu_g18p" (A19).
// Hardware NAX (Neural Accelerator) requires gen >= 18 on phone ('p') tiers
// and gen >= 17 on desktop/tablet tiers (M5+ / Apple10+).
inline bool architecture_supports_nax(const char* arch_name) {
  if (!arch_name) {
    return false;
  }
  const size_t len = std::strlen(arch_name);
  if (len < 3) {
    return false;
  }
  const unsigned char tier = static_cast<unsigned char>(arch_name[len - 1]);
  if (!std::isalpha(tier)) {
    return false;
  }
  size_t pos = len - 1;
  while (pos > 0 && std::isdigit(static_cast<unsigned char>(arch_name[pos - 1]))) {
    --pos;
  }
  if (pos == len - 1 || pos == 0 || arch_name[pos - 1] != 'g') {
    return false;
  }
  if (pos >= 2 && arch_name[pos - 2] != '_') {
    return false;
  }
  int gen = 0;
  for (size_t i = pos; i < len - 1; ++i) {
    gen = gen * 10 + (arch_name[i] - '0');
    if (gen > 1000) {
      return true;
    }
  }
  const int min_gen = (tier == 'p' || tier == 'P') ? 18 : 17;
  return gen >= min_gen;
}

inline bool device_supports_metal4_nax(MTL::Device* mtl_device) {
  if (!mtl_device) {
    return false;
  }
  // Match MLX's OS availability requirement and exclude GPUs (such as M1-M4 / A18
  // on macOS 26+) that expose Metal 4 APIs without hardware NAX units.
  bool os_has_nax = false;
  if (__builtin_available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) {
    os_has_nax = true;
  }
  if (!os_has_nax) {
    return false;
  }
  // MTL::GPUFamilyMetal4 == 5002.
  if (!mtl_device->supportsFamily(static_cast<MTL::GPUFamily>(5002))) {
    return false;
  }
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  auto* arch = mtl_device->architecture();
  const char* arch_name =
      (arch && arch->name()) ? arch->name()->utf8String() : nullptr;
  return architecture_supports_nax(arch_name);
}

}  // namespace ort_mlx
