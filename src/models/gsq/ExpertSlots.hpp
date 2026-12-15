#pragma once

#include "Qwen4Exp.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace aila::gsq {

// Per-layer LRU. Protect the entire route before selecting any victims. An
// early miss must never overwrite a hit needed by a later rank in this token.
class ExpertSlots {
public:
    using Model = Qwen4Exp;
    using Ids = std::array<size_t, Model::Used>;
    struct Update {
        Ids slots;
        std::array<bool, Model::Used> upload;
        size_t evictions = 0;
    };

    explicit ExpertSlots(size_t count) : capacity(count) {
        if (count < Model::Used || count > Model::Experts) throw std::invalid_argument("Invalid GSQ slot count");
        owner.fill(Model::Experts);
        slotOf.fill(Model::Experts);
    }

    Update Reserve(const Ids& ids) {
        Update plan{};
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= Model::Experts || std::find(ids.begin(), ids.begin()+i, ids[i]) != ids.begin()+i)
                throw std::invalid_argument("Invalid or duplicate expert id");
        }
        ++clock;
        for (size_t id : ids) {
            if (slotOf[id] < capacity) lastUsed[slotOf[id]] = clock;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            auto& slot = slotOf[ids[i]];
            if (slot == Model::Experts) {
                slot = std::min_element(lastUsed.begin(), lastUsed.begin()+capacity) - lastUsed.begin();
                if (owner[slot] != Model::Experts) {
                    slotOf[owner[slot]] = Model::Experts;
                    ++plan.evictions;
                }
                owner[slot] = ids[i];
                lastUsed[slot] = clock;
                plan.upload[i] = true;
            }
            plan.slots[i] = slot;
        }
        return plan;
    }

private:
    size_t capacity;
    uint64_t clock = 0;
    std::array<uint64_t, Model::Experts> lastUsed{};
    std::array<size_t, Model::Experts> owner, slotOf;
};
} // namespace aila::gsq
