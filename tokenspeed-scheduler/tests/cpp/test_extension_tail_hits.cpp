// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// Multi-turn extension hits with the Gemma 4 cache shape (two full-attention
// groups, five 1024-token sliding groups, 64-token pages, no State group).
// Turn N+1's prompt contains the whole turn-N prompt followed by new tokens.
// Whatever the turn-N prompt's tail length (its length modulo the page size),
// turn N+1 must resume at the last page boundary of the turn-N prompt: the
// full-attention pages below it are published, and so is the sliding lookback
// the boundary needs.
#include <gtest/gtest.h>
#include <cstdint>
#include <string>
#include <vector>
#include "integration_test_helper.h"
namespace tokenspeed::test {
namespace {
struct ExtensionShape {
    std::int32_t block_granularity;  // sliding/full block size: 64 (whole page) or 16
    std::int32_t generated;          // decode steps of each turn
    // Tokens at the end of the turn-N prompt the turn-N+1 prompt does not
    // repeat. Gemma 4's generation prompt ends with an empty thought channel
    // ("<|channel>thought\n<channel|>", 4 tokens) that the rendered history of
    // the next turn omits; 0 is a template that repeats the prompt verbatim.
    std::int32_t dropped;
};
class ExtensionTailHitSuite : public SchedulerTestSuite, public ::testing::WithParamInterface<ExtensionShape> {
protected:
    static constexpr std::int32_t kP = 64;
    static constexpr std::int32_t kWindow = 1024;
    static constexpr std::int32_t kSlidingGroups = 5;
    static constexpr std::int32_t kFullGroups = 2;
    SchedulerConfig MakeConfig() override {
        const std::int32_t g = GetParam().block_granularity;
        const std::int32_t pool = 1 + 1024 * (kP / g);
        SchedulerConfig cfg{};
        cfg.prefix_granularity = kP;
        cfg.device_allocator.total_pages = 1025;
        cfg.host_allocator.total_pages = 0;
        cfg.disable_l2_cache = true;
        cfg.max_scheduled_tokens = 8192;
        cfg.max_batch_size = 16;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.overlap_schedule_depth = 1;
        cfg.enable_mixed_prefill_decode = true;
        for (std::int32_t i = 0; i < kFullGroups; ++i) {
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = "full_attention_" + std::to_string(i),
                .block_granularity = g,
                .total_pages = pool,
                .cache_blocks_per_lcm_block = kP / g,
                .attn_kind = AttnKind::kFull,
            });
        }
        for (std::int32_t i = 0; i < kSlidingGroups; ++i) {
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = "sliding_attention_" + std::to_string(i),
                .block_granularity = g,
                .total_pages = pool,
                .cache_blocks_per_lcm_block = kP / g,
                .attn_kind = AttnKind::kSlidingWindow,
                .sliding_window_tokens = kWindow,
            });
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
    // One request: prefill, `generated` decode steps, finish. Returns the
    // boundary its prefill resumed at.
    std::int32_t Run(const std::string& id, const std::vector<std::int32_t>& prompt, std::int32_t generated,
                     std::int32_t next_token) {
        Submit(RequestSpec{.request_id = id, .tokens = prompt, .max_new_tokens = generated + 1});
        const ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(prefill);
        EXPECT_NE(batch, nullptr) << id;
        if (batch == nullptr) {
            return -1;
        }
        EXPECT_EQ(batch->request_ids, std::vector<std::string>{id});
        const std::int32_t hit = batch->extend_prefix_lens.at(0);
        for (std::int32_t step = 0; step < generated; ++step) {
            SendForwardDone(id, {next_token + step});
            PlanOnce();
        }
        SendForwardDone(id, {next_token + generated});
        SendFinish(id);
        PlanOnce();
        return hit;
    }
};
// P7 (2009 tokens, tail 25) -> P8 (4096 + r tokens, contains P7) -> P9 (P8 plus
// 960 new tokens, after dropping the last `dropped` tokens of P8). P9 must
// resume at least at the last page boundary of the shared prefix,
// floor((len(P8) - dropped) / 64) * 64 (a token-level hit above it is fine).
TEST_P(ExtensionTailHitSuite, ExtensionHitDoesNotDependOnThePreviousPromptTail) {
    const std::int32_t generated = GetParam().generated;
    std::vector<std::int32_t> failing_tails;
    for (std::int32_t r = 0; r < kP; ++r) {
        SetUp();
        const std::vector<std::int32_t> p7 = MakeTokens(2009, 1);
        std::vector<std::int32_t> p8 = p7;
        for (std::int32_t i = 0; i < 60; ++i) {
            p8.push_back(100000 + i);  // turn 7's reply as the conversation holds it
        }
        const std::int32_t p8_len = 4096 + r;
        for (std::int32_t i = static_cast<std::int32_t>(p8.size()); i < p8_len; ++i) {
            p8.push_back(200000 + i);  // turn 8's new user message
        }
        const std::int32_t dropped = GetParam().dropped;
        std::vector<std::int32_t> p9(p8.begin(), p8.end() - dropped);
        for (std::int32_t i = 0; i < 60 + 900; ++i) {
            p9.push_back(300000 + i);
        }
        EXPECT_EQ(Run("p7", p7, generated, 500000), 0);
        const std::int32_t hit8 = Run("p8", p8, generated, 510000);
        EXPECT_GE(hit8, 2009 / kP * kP) << "tail " << r;
        EXPECT_LE(hit8, 2009) << "tail " << r;
        const std::int32_t hit9 = Run("p9", p9, generated, 520000);
        const std::int32_t shared = p8_len - dropped;
        const std::int32_t expected = shared / kP * kP;
        if (hit9 < expected || hit9 > shared) {
            failing_tails.push_back(r);
            ADD_FAILURE() << "tail " << r << ": P9 resumed at " << hit9 << ", expected >= " << expected << " (P8 length " << p8_len << ")";
        }
    }
    EXPECT_TRUE(failing_tails.empty()) << failing_tails.size() << " of " << kP << " tails lose the extension";
}
INSTANTIATE_TEST_SUITE_P(Gemma4Shape, ExtensionTailHitSuite,
                         ::testing::Values(ExtensionShape{64, 1, 0}, ExtensionShape{64, 100, 0},
                                           ExtensionShape{16, 1, 0}, ExtensionShape{16, 100, 0},
                                           ExtensionShape{64, 0, 4}, ExtensionShape{64, 1, 4},
                                           ExtensionShape{64, 100, 4}, ExtensionShape{16, 1, 4},
                                           ExtensionShape{16, 100, 4}),
                         [](const ::testing::TestParamInfo<ExtensionShape>& info) {
                             return "Block" + std::to_string(info.param.block_granularity) + "Gen" +
                                    std::to_string(info.param.generated) + "Drop" +
                                    std::to_string(info.param.dropped);
                         });
}  // namespace
}  // namespace tokenspeed::test
