// Host checks for the draft depth policy and the lookup gate.
#include "engine/spec_policy.h"

#include <cstdio>
#include <cstdlib>

using namespace chonkengine::engine;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

int main() {
    // Depth holds for eight rounds, then moves one step at a time and stays in [1, 3].
    DraftDepthPolicy good(2);
    for (int i = 0; i < 7; ++i) good.observe(2, 2);
    CHECK(good.depth() == 2);
    good.observe(2, 2);
    CHECK(good.depth() == 3);
    for (int i = 0; i < 40; ++i) good.observe(3, 3);
    CHECK(good.depth() == 3);
    CHECK(good.acceptance() > 0.9);

    DraftDepthPolicy bad(3);
    for (int i = 0; i < 8; ++i) bad.observe(0, 3);
    CHECK(bad.depth() == 2);
    for (int i = 0; i < 40; ++i) bad.observe(0, bad.depth());
    CHECK(bad.depth() == 1);
    CHECK(bad.acceptance() < 0.1);
    // The window forgets, so a request that turns predictable climbs back.
    for (int i = 0; i < 80; ++i) bad.observe(bad.depth(), bad.depth());
    CHECK(bad.depth() == 3);

    // Rounds without drafts carry no information.
    DraftDepthPolicy idle(2);
    for (int i = 0; i < 100; ++i) idle.observe(0, 0);
    CHECK(idle.depth() == 2);

    // Lookup: weak proposals lose to MTP and strong ones win well below the old 0.96 bar.
    CHECK(choose_lookup(7, 0.30, 2, 0.6, 2).tokens == 0);
    CHECK(choose_lookup(7, 0.80, 2, 0.6, 2).tokens >= 4);
    CHECK(choose_lookup(7, 0.97, 2, 0.6, 2).tokens == 7);
    CHECK(choose_lookup(0, 0.97, 2, 0.6, 2).tokens == 0);
    // Better MTP acceptance raises the bar.
    CHECK(choose_lookup(7, 0.75, 3, 0.95, 3).tokens == 0);
    // With no MTP draft waiting, a weak proposal can still beat a plain step.
    CHECK(choose_lookup(7, 0.45, 0, 0.6, 2).tokens > 0);
    // Keep MTP drafts ready when the proposal will probably break off.
    CHECK(choose_lookup(7, 0.80, 2, 0.6, 2).draft_mtp);
    CHECK(!choose_lookup(7, 0.97, 2, 0.6, 2).draft_mtp);

    double first = 1.0;
    for (double p = 0.0; p < 1.0; p += 0.01) {
        const auto c = choose_lookup(7, p, 2, 0.6, 2);
        if (c.tokens > 0) { first = p; break; }
    }
    std::printf("[PASS] spec policy; lookup beats MTP-2 at acceptance 0.60 from p=%.2f\n", first);
}
