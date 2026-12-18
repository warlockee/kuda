// SPDX-License-Identifier: Apache-2.0
// Optional sm_70 image. Instantiate the same checked paged attention code
// with one CTA per KV head and partition, sharing each K/V across 7 queries.
// The normal FA3 image and its other head ratios remain independent.
#include "../fa3.cu"

FA3_CACHE(f16,H,128,7)
