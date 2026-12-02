#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include "mlx/allocator.h"
#include "mlx/mlx.h"
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

typedef void (*NXRTNativeRelease)(void*);
@interface NXRTNativeFundingOwner : NSObject {
 @private
  void* grant_;
  NXRTNativeRelease release_;
}
- (instancetype)initWithGrant:(void*)grant release:(NXRTNativeRelease)release;
@end
@implementation NXRTNativeFundingOwner
- (instancetype)initWithGrant:(void*)grant release:(NXRTNativeRelease)release {
  self = [super init];
  if (self) { grant_ = grant; release_ = release; }
  return self;
}
- (void)dealloc { if (grant_) release_(grant_); }
@end

namespace nxrt::mlx_native {
using mlx::core::allocator::Buffer;
static char funding_key;
class Arena final : public mlx::core::allocator::Allocator {
 public:
  Arena(size_t capacity, NXRTNativeFundingOwner* funding)
      : funding_(funding), device_(MTLCreateSystemDefaultDevice()) {
    if (!device_) throw std::runtime_error("Metal arena requires an available device");
    auto* descriptor = [[MTLHeapDescriptor alloc] init];
    descriptor.size = capacity;
    descriptor.storageMode = MTLStorageModeShared;
    descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    heap_ = [device_ newHeapWithDescriptor:descriptor];
    if (!heap_) throw std::runtime_error("Metal refused the admitted arena capacity");
    if (heap_.size > capacity) throw std::runtime_error("Metal heap exceeded admitted capacity");
    objc_setAssociatedObject(heap_, &funding_key, funding_, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  }
  ~Arena() override {
    @autoreleasepool { idle_.clear(); heap_=nil; funding_=nil; device_=nil; }
  }
  size_t capacity() const { return heap_.size; }
  Buffer malloc(size_t size) override {
    @autoreleasepool {
    if (!size) return Buffer(nullptr);
    std::lock_guard guard(mutex_);
    auto found = idle_.find(size);
    id<MTLBuffer> buffer;
    if (found != idle_.end() && !found->second.empty()) {
      buffer = found->second.back(); found->second.pop_back();
    }
    else {
      buffer = new_buffer(size);
      if (!buffer) {
        idle_.clear();
        buffer = new_buffer(size);
      }
    }
    if (!buffer) throw std::runtime_error("Metal scoped arena exhausted; increase the explicit whole-operation capacity");
    return Buffer((__bridge_retained void*)buffer);
    }
  }
  void free(Buffer buffer) override {
    @autoreleasepool {
    if (!buffer.ptr()) return;
    id<MTLBuffer> owned = (__bridge_transfer id<MTLBuffer>)buffer.ptr();
    if (owned.heap != heap_) std::terminate();
    std::lock_guard guard(mutex_);
    try { idle_[owned.length].push_back(owned); }
    catch (const std::bad_alloc&) {}
    }
  }
  size_t size(Buffer buffer) const override {
    @autoreleasepool {
    if (!buffer.ptr()) return 0;
    id<MTLBuffer> owned = (__bridge id<MTLBuffer>)buffer.ptr();
    return owned.length;
    }
  }
 private:
  id<MTLBuffer> new_buffer(size_t size) {
    auto buffer = [heap_ newBufferWithLength:size options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (buffer) objc_setAssociatedObject(buffer, &funding_key, funding_, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return buffer;
  }
  NXRTNativeFundingOwner* funding_;
  id<MTLDevice> device_;
  id<MTLHeap> heap_;
  std::mutex mutex_;
  std::unordered_map<size_t, std::vector<id<MTLBuffer>>> idle_;
};
} // namespace nxrt::mlx_native


#include "nxrt_native_arena.h"
#include <cstdio>
#include <limits>
#include <unistd.h>
#include <cstring>
#include <utility>
using Arena = nxrt::mlx_native::Arena;
using ArenaHandle = std::shared_ptr<Arena>;
static void message(char* out, size_t n, const char* text) noexcept { if (out && n) std::snprintf(out,n,"%s",text); }
class Owner {
 public:
  Owner(void* context,NxrtReleaseOwner release):context_(context),release_(release) {}
  Owner(Owner&& other) noexcept :context_(std::exchange(other.context_,nullptr)),release_(other.release_) {}
  Owner(const Owner&)=delete;
  Owner& operator=(const Owner&)=delete;
  void disarm() noexcept { context_=nullptr; }
  ~Owner(){if(context_)release_(context_);}
 private: void* context_; NxrtReleaseOwner release_;
};
class Loan final : public mlx::core::allocator::Allocator {
 public:
  Loan(ArenaHandle arena,std::shared_ptr<Owner> owner):arena_(std::move(arena)),owner_(std::move(owner)) {}
  mlx::core::allocator::Buffer malloc(size_t n) override {return arena_->malloc(n);}
  void free(mlx::core::allocator::Buffer buffer) override {arena_->free(buffer);}
  size_t size(mlx::core::allocator::Buffer buffer) const override {return arena_->size(buffer);}
 private:
  ArenaHandle arena_;
  std::shared_ptr<Owner> owner_;
};
static int32_t capacity(void*,uint64_t requested,uint64_t* rounded,char* error,size_t n) noexcept {
 @autoreleasepool {
  if(rounded)*rounded=0;
  auto device=MTLCreateSystemDefaultDevice();
  if(!device || !device.hasUnifiedMemory){message(error,n,"scoped Metal heap requires a unified-memory device; no physical Host funding source was inferred for this device");return NXRT_ARENA_UNSUPPORTED;}
  if(!rounded || !requested || requested>std::numeric_limits<size_t>::max()){message(error,n,"native arena requested/output capacity is invalid");return NXRT_ARENA_INVALID;}
  auto need=[device heapBufferSizeAndAlignWithLength:static_cast<size_t>(requested) options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  size_t alignment=std::max(static_cast<size_t>(sysconf(_SC_PAGESIZE)),static_cast<size_t>(need.align));
  if(!alignment || need.size>std::numeric_limits<size_t>::max()-(alignment-1)){message(error,n,"native arena rounded capacity overflows");return NXRT_ARENA_INVALID;}
  *rounded=((need.size+alignment-1)/alignment)*alignment; return NXRT_ARENA_OK;
 }
}
static int32_t create(void*,uint64_t bytes,void* funding,NxrtReleaseOwner release,void** out,char* error,size_t n) noexcept {
 @autoreleasepool {
  if(out)*out=nullptr;
  if(!funding || !release){message(error,n,"native arena requires a valid transferred funding/release pair");return NXRT_ARENA_INVALID;}
  Owner transferred(funding,release);
  try {
   NXRTNativeFundingOwner* owner=[[NXRTNativeFundingOwner alloc] initWithGrant:funding release:release];
   if(!owner){message(error,n,"native funding owner allocation failed");return NXRT_ARENA_ALLOCATION_FAILED;}
   transferred.disarm();
   uint64_t rounded=0;
   if(!out || capacity(nullptr,bytes,&rounded,error,n)!=NXRT_ARENA_OK || rounded!=bytes){message(error,n,"admit the queried rounded capacity before native arena creation");return NXRT_ARENA_INVALID;}
   *out=new ArenaHandle(std::make_shared<Arena>(static_cast<size_t>(bytes),owner)); return NXRT_ARENA_OK;
  } catch(const std::exception& e){message(error,n,e.what());return NXRT_ARENA_ALLOCATION_FAILED;}
  catch(...){message(error,n,"native arena construction failed; RAII released its synchronous backing");return NXRT_ARENA_ALLOCATION_FAILED;}
 }
}
static void destroy(void* arena) noexcept { @autoreleasepool {delete static_cast<ArenaHandle*>(arena);} }
static int32_t activate(void* arena,void* owned,NxrtReleaseOwner release,NxrtArenaCall call,void* data,char* error,size_t n) noexcept {
 @autoreleasepool {
 if(!owned || !release){message(error,n,"native allocator activation requires a live transferred scope owner");return NXRT_ARENA_INVALID;}
 Owner guard(owned,release);
 try {
  // Construct the owner guard before any fallible allocation. Base arena has no
  // link to Loan, so cached Data -> Loan -> Scope -> Base cannot make a cycle.

  if(!arena || !call){message(error,n,"native allocator activation requires arena/callback");return NXRT_ARENA_INVALID;}
  auto loan=std::make_shared<Loan>(*static_cast<ArenaHandle*>(arena),std::make_shared<Owner>(std::move(guard)));
  mlx::core::allocator::ScopedAllocator scope(loan); call(data); return NXRT_ARENA_OK;
 } catch(const std::exception& e){message(error,n,e.what());return NXRT_ARENA_EXECUTION_FAILED;}
 catch(...){message(error,n,"native allocator activation failed");return NXRT_ARENA_EXECUTION_FAILED;}
 }
}
extern "C" __attribute__((visibility("default"))) int32_t nxrt_mlx_get_native_arena_factory(uint32_t version,const NxrtNativeArenaFactory** out,char* error,size_t n) noexcept {
 if(out)*out=nullptr;
 if(!out || version!=NXRT_NATIVE_ARENA_VERSION){message(error,n,"request native arena factory version 1 with a writable output");return NXRT_ARENA_UNSUPPORTED;}
 static const auto factory=[] {
  NxrtNativeArenaFactory value{};value.struct_size=sizeof(value);value.version=NXRT_NATIVE_ARENA_VERSION;
  const uint8_t protocol[8]={0x4d,0x4c,0x58,0x41,0x52,0x45,0x4e,1};std::memcpy(value.binding,protocol,8);
  auto context=reinterpret_cast<uintptr_t>(&nxrt::mlx_native::funding_key);static_assert(sizeof(context)<=8);std::memcpy(value.binding+8,&context,sizeof(context));
  value.device_kind=NXRT_DEVICE_MLX;value.device_index=mlx::core::Device(mlx::core::Device::gpu).index;
  value.funding_tier=NXRT_FUNDING_HOST;value.supported_classes=0xf;
  value.capacity=capacity;value.create=create;value.destroy=destroy;value.activate=activate;return value;
 }();
 *out=&factory;return NXRT_ARENA_OK;
}

// Borrowed Data and Metal buffers independently keep the actual original owner.
// This allocator cannot allocate workspace and never implies immutable contents.
#include "nxrt_input_backing.h"
using mlx::core::allocator::Buffer;
class BorrowedSource final : public mlx::core::allocator::Allocator {
 public:
  BorrowedSource(NXRTNativeFundingOwner* owner, void* buffer)
      : owner_(owner), buffer_(buffer) {}
  Buffer malloc(size_t) override {
    throw std::runtime_error("borrowed source cannot allocate workspace; use the operation's explicit Step scope");
  }
  void free(Buffer) override { std::terminate(); }
  size_t size(Buffer buffer) const override {
    if (buffer.ptr()!=buffer_) throw std::runtime_error("borrowed buffer does not belong to its retained origin");
    return ((__bridge id<MTLBuffer>)buffer.ptr()).length;
  }
 private:
  [[maybe_unused]] NXRTNativeFundingOwner* owner_;
  void* buffer_;
};
static int32_t import_borrowed(void* descriptor, const void* base,
    uint64_t backing_bytes, uint64_t offset, uint64_t bytes,
    Owner transferred, void* owned, NxrtReleaseOwner release,
    char* error, size_t n) noexcept {
 @autoreleasepool {
  try {
    if (!descriptor || !base || offset>backing_bytes || bytes>backing_bytes-offset) {
      message(error,n,"borrowed import requires an in-bounds original backing and live descriptor");
      return NXRT_ARENA_INVALID;
    }
    auto& prototype=*static_cast<mlx::core::array*>(descriptor);
    if (prototype.nbytes()!=bytes) {
      message(error,n,"borrowed import shape/dtype byte size differs from its checked input view");
      return NXRT_ARENA_INVALID;
    }
    auto device=MTLCreateSystemDefaultDevice();
    const long queried_page=sysconf(_SC_PAGESIZE);
    if (!device || !device.hasUnifiedMemory || queried_page<=0 || !bytes) {
      message(error,n,"borrowed import requires a nonempty view on a unified-memory Metal device");
      return NXRT_ARENA_UNSUPPORTED;
    }
    const uint64_t page=static_cast<uint64_t>(queried_page);
    const uint64_t start=offset/page*page;
    const uint64_t end=offset+bytes;
    if (end>UINT64_MAX-(page-1)) {
      message(error,n,"borrowed import page rounding overflows");return NXRT_ARENA_INVALID;
    }
    const uint64_t rounded_end=(end+page-1)/page*page;
    if (reinterpret_cast<uintptr_t>(base)%page ||
        rounded_end>backing_bytes || rounded_end-start>device.maxBufferLength ||
        (offset-start)%prototype.itemsize()) {
      message(error,n,"borrowed import page/alignment extent is not supported inside the original backing; use an invocation-scoped copy");
      return NXRT_ARENA_UNSUPPORTED;
    }
    NXRTNativeFundingOwner* owner=[[NXRTNativeFundingOwner alloc] initWithGrant:owned release:release];
    if (!owner) throw std::bad_alloc();
    transferred.disarm();
    void* data=static_cast<char*>(const_cast<void*>(base))+start;
    id<MTLBuffer> buffer=[device newBufferWithBytesNoCopy:data length:rounded_end-start
        options:MTLResourceStorageModeShared deallocator:nil];
    if (!buffer) {
      message(error,n,"Metal refused the retained input range; use an invocation-scoped copy");
      return NXRT_ARENA_UNSUPPORTED;
    }
    objc_setAssociatedObject(buffer,&nxrt::mlx_native::funding_key,owner,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    // Data and its buffer each pin the original allocation through escaped views
    // and actual command-buffer completion. Custom-deleter Data cannot donate.
    void* raw=(__bridge void*)buffer;
    auto origin=std::make_shared<BorrowedSource>(owner,raw);
    auto deleter=[buffer](Buffer) mutable { @autoreleasepool { buffer=nil; } };
    mlx::core::array imported(mlx::core::allocator::Data(Buffer(raw),std::move(deleter),origin),
                              prototype.shape(),prototype.dtype());
    imported.copy_shared_buffer(imported,imported.strides(),imported.flags(),imported.size(),
                                (offset-start)/prototype.itemsize());
    prototype=std::move(imported);
    return NXRT_ARENA_OK;
  } catch(const std::exception& e) {message(error,n,e.what());return NXRT_ARENA_EXECUTION_FAILED;}
  catch(...) {message(error,n,"borrowed Metal source import failed; original owner was consumed");return NXRT_ARENA_EXECUTION_FAILED;}
 }
}
extern "C" int32_t nxrt_mlx_import_immutable(
    void* descriptor, const NxrtSourceInfo* source, void* owned,
    NxrtReleaseOwner release, char* error, size_t n) noexcept {
 if (!owned || !release) {
   message(error,n,"immutable import requires a transferred source owner/release pair");return NXRT_ARENA_INVALID;
 }
 Owner transferred(owned,release);
 if (!source || source->struct_size<sizeof(NxrtSourceInfo) ||
     source->present!=1 || !source->identity || source->funding_tier!=NXRT_FUNDING_HOST ||
     source->funded_bytes!=source->backing_bytes) {
   message(error,n,"immutable import requires an actual complete funded Host source");return NXRT_ARENA_INVALID;
 }
 return import_borrowed(descriptor,source->base,source->backing_bytes,
     source->view_offset,source->view_bytes,std::move(transferred),owned,release,error,n);
}
extern "C" int32_t nxrt_mlx_import_input(
    void* descriptor, const NxrtInputBackingInfo* input, void* owned,
    NxrtReleaseOwner release, char* error, size_t n) noexcept {
 if (!owned || !release) {
   message(error,n,"input import requires a transferred original owner/release pair");return NXRT_ARENA_INVALID;
 }
 Owner transferred(owned,release);
 if (!input || input->struct_size<sizeof(NxrtInputBackingInfo) || input->present!=1 ||
     (input->device_kind!=NXRT_DEVICE_CPU && input->device_kind!=NXRT_DEVICE_COREML && input->device_kind!=NXRT_DEVICE_MLX) ||
     input->range_offset!=input->origin_offset) {
   message(error,n,"input import requires checked contiguous host-accessible original backing");return NXRT_ARENA_INVALID;
 }
 return import_borrowed(descriptor,input->base,input->backing_bytes,
     input->origin_offset,input->range_bytes,std::move(transferred),owned,release,error,n);
}
