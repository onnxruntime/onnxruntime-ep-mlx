// Ownership oracle for the explicit completion-test-probe feature only.
// Uses real malloc/free storage, not Metal buffers or a synthetic quota ledger.
#include <mlx/allocator.h>
#include <mlx/allocator_epoch.h>
#include <mlx/array.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace mx = mlx::core;
namespace alloc = mlx::core::allocator;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class RecordingAllocator final : public alloc::Allocator {
 public:
  ~RecordingAllocator() override {
    // A failed oracle must not leak its physical test allocation.
    if (live_) std::free(live_);
  }
  alloc::Buffer malloc(size_t bytes) override {
    if (live_) throw std::runtime_error("storage oracle unexpectedly allocated twice concurrently");
    void* pointer = std::malloc(bytes ? bytes : 1);
    if (!pointer) throw std::bad_alloc();
    live_ = pointer;
    bytes_ = bytes;
    ++allocations;
    return alloc::Buffer(pointer);
  }
  void free(alloc::Buffer buffer) noexcept override {
    if (!live_ || buffer.ptr() != live_) {
      invalid_free = true;
      return;
    }
    std::free(live_);
    live_ = nullptr;
    ++frees;
  }
  size_t size(alloc::Buffer buffer) const override {
    if (!live_ || buffer.ptr() != live_) {
      throw std::runtime_error("storage oracle queried a foreign or released buffer");
    }
    return bytes_;
  }
  const void* live() const { return live_; }
  size_t allocations{0};
  size_t frees{0};
  bool invalid_free{false};

 private:
  void* live_{nullptr};
  size_t bytes_{0};
};

void array_alias_and_storage_lease() {
  auto recording = std::make_shared<RecordingAllocator>();
  std::optional<mx::array> original;
  {
    // Existing owned-Data factory selects its allocator through a short RAII
    // scope. No GPU/default stream is created; caller allocator TLS is restored.
    alloc::ScopedAllocator scope(recording);
    original.emplace(alloc::malloc(4 * sizeof(float)), mx::Shape{4}, mx::float32);
  }
  require(original->is_donatable(), "unique ordinary Data must initially be donatable");
  const void* identity = original->buffer().ptr();
  auto completion = original->data_shared_ptr()->retain_storage();
  require(original->is_donatable(), "physical completion lease must not create a Data alias");
  require(recording->live() == identity, "completion lease must preserve original physical storage");
  {
    // A separate descriptor sharing the SAME Data is a real array alias.
    // This tests Data uniqueness, not only shared ArrayDesc uniqueness.
    mx::array alias(mx::Shape{4}, mx::float32, nullptr, {});
    alias.copy_shared_buffer(*original);
    require(alias.id() != original->id(), "alias fixture needs distinct array descriptors");
    require(alias.data_shared_ptr().get() == original->data_shared_ptr().get(),
            "alias fixture must share actual Data");
    require(!original->is_donatable() && !alias.is_donatable(),
            "a real Data alias must prevent donation despite completion leases");
  }
  require(original->is_donatable(), "dropping the real alias must restore unique Data donation");
  original.reset();
  require(recording->frees == 0 && recording->live() == identity,
          "dropping Data must not release storage while completion retains it");
  completion.reset();
  require(recording->allocations == 1 && recording->frees == 1 && !recording->invalid_free,
          "final completion release must free original storage exactly once");
}

void completed_origin_epoch_and_later_lease() {
  auto recording = std::make_shared<RecordingAllocator>();
  auto epoch_a = std::make_shared<alloc::AllocationEpoch>(recording);
  std::optional<alloc::Data> data;
  {
    alloc::ScopedAllocator scope(epoch_a);
    data.emplace(alloc::malloc(4 * sizeof(float)));
  }
  const void* identity = data->buffer().ptr();
  auto lease_a = data->retain_storage();
  auto later_lease_b = data->retain_storage();
  epoch_a->complete();
  data.reset();
  lease_a.reset();
  epoch_a.reset();
  require(recording->frees == 0 && recording->live() == identity,
          "completed origin epoch must not free storage still held by a later completion lease");
  later_lease_b.reset();
  require(recording->allocations == 1 && recording->frees == 1 && !recording->invalid_free,
          "last later lease must release through the completed original epoch exactly once");
}

void moved_custom_deleter_waits_for_completion() {
  auto recording = std::make_shared<RecordingAllocator>();
  auto deleter_calls = std::make_shared<size_t>(0);
  {
    auto buffer = recording->malloc(4 * sizeof(float));
    std::optional<alloc::Data> original(std::in_place, buffer,
        [recording, deleter_calls](alloc::Buffer released) {
          ++*deleter_calls;
          recording->free(released);
        }, recording);
    require(!original->is_owned(), "custom-deleter Data must remain non-donatable foreign ownership");
    alloc::Data moved(std::move(*original));
    require(original->buffer().ptr() == nullptr && !original->is_owned(),
            "move must disarm the original Data wrapper");
    original.reset();
    auto completion = moved.retain_storage();
    std::optional<alloc::Data> moved_again(std::in_place, std::move(moved));
    require(moved.buffer().ptr() == nullptr && !moved.is_owned(),
            "a second move must also leave a disarmed Data wrapper");
    moved_again.reset();
    require(*deleter_calls == 0 && recording->frees == 0,
            "custom deleter must wait for final physical completion ownership");
    completion.reset();
    require(*deleter_calls == 1 && recording->frees == 1,
            "completion must invoke the original custom deleter exactly once");
  }
  require(*deleter_calls == 1 && recording->allocations == 1 && recording->frees == 1 &&
              !recording->invalid_free,
          "moved-from Data destruction must not repeat physical release");
}
} // namespace

extern "C" int nxrt_mlx_probe_storage_contract(char* error, size_t capacity) noexcept {
  if (error && capacity) error[0] = '\0';
  try {
    array_alias_and_storage_lease();
    completed_origin_epoch_and_later_lease();
    moved_custom_deleter_waits_for_completion();
    return 0;
  } catch (const std::exception& failure) {
    if (error && capacity) std::snprintf(error, capacity, "%s", failure.what());
    return 1;
  } catch (...) {
    if (error && capacity) std::snprintf(error, capacity, "storage ownership oracle failed without a C++ diagnostic");
    return 2;
  }
}
