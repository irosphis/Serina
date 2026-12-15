#pragma once

#include <aurex/context.hpp>

namespace aila::gsq {
class Commands {
public:
    explicit Commands(aurex::Context& ctx) {
        ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC};
        desc.commandQueueGroupOrdinal = ctx.compute_ordinal();
        aurex::ze_check(zeCommandListCreate(ctx.ze_context(), ctx.ze_device(), &desc, &list), "GSQ command list");
    }
    ~Commands() { zeCommandListDestroy(list); }
    Commands(const Commands&) = delete;
    Commands& operator=(const Commands&) = delete;

    void Barrier() const {
        aurex::ze_check(zeCommandListAppendBarrier(list, nullptr, 0, nullptr), "GSQ barrier");
    }
    void Copy(void* dst, const void* src, size_t bytes) const {
        aurex::ze_check(zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr), "GSQ copy");
    }
    ze_command_list_handle_t list = nullptr;
};
} // namespace aila::gsq
