/*
 * Copyright © 2026 Lagov Igor
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 */

#include "terakan_nir.h"

#include <stdlib.h>
#include <string.h>

/* O17 experiment: merge consecutive scalar 32-bit buffer resource loads
 * (nir_intrinsic_load_buffer_resource_r600, format R32_UINT) whose byte
 * addresses differ by exactly one element (4 bytes) into a single vector
 * load (R32G32 / R32G32B32 / R32G32B32A32), which SFN emits as one VTX
 * fetch instead of N scalar fetches.
 *
 * Runs after bindings lowering and after r600_lower_and_optimize_nir
 * (which unrolls small constant-trip loops of the ncnn shaders), i.e. on
 * the IR that SFN actually consumes.
 *
 * Robustness note: on Evergreen the hardware bounds check for buffer
 * fetches larger than 4 bytes does not cover the whole element (see the
 * long comment at terakan_physical_device.c robustBufferAccess). Merging
 * therefore trades robustBufferAccess exactness for throughput, like
 * the pre-existing vertex fetch behavior. The pass is gated by the
 * TERAKAN_SSBO_COALESCE environment variable at the call site; do not
 * enable it unconditionally without accepting that tradeoff.
 */

struct coalesce_entry {
   nir_intrinsic_instr *instr;
   nir_def *root;      /* SSA root of the address, NULL for absolute const */
   int64_t total_off;  /* intrinsic base field + constant part of address */
};

struct coalesce_group {
   struct coalesce_entry entries[4];
   unsigned count;
   nir_def *resource_index;
   unsigned id_base;
   unsigned access;
   unsigned flags;
   unsigned base_field;
   bool active;
};

static bool
def_as_const_u32(nir_def *def, uint32_t *out)
{
   if (def->parent_instr->type != nir_instr_type_load_const)
      return false;
   *out = nir_instr_as_load_const(def->parent_instr)->value[0].u32;
   return true;
}

/* Decompose an address SSA into (root, constant offset) by walking
 * through iadd/mov chains with constant operands. root is NULL when the
 * whole address is a known constant (then *off is the absolute value).
 */
static void
decompose_addr(nir_def *def, nir_def **root_out, int64_t *off_out)
{
   int64_t off = 0;
   nir_def *cur = def;

   while (true) {
      if (cur->parent_instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(cur->parent_instr);
         if (alu->op == nir_op_mov) {
            cur = alu->src[0].src.ssa;
            continue;
         }
         if (alu->op == nir_op_iadd) {
            uint32_t c0, c1;
            bool is_c0 = def_as_const_u32(alu->src[0].src.ssa, &c0);
            bool is_c1 = def_as_const_u32(alu->src[1].src.ssa, &c1);
            if (is_c0 && !is_c1) {
               off += (int32_t)c0;
               cur = alu->src[1].src.ssa;
               continue;
            }
            if (is_c1 && !is_c0) {
               off += (int32_t)c1;
               cur = alu->src[0].src.ssa;
               continue;
            }
         }
      }
      break;
   }

   uint32_t absolute;
   if (def_as_const_u32(cur, &absolute)) {
      *root_out = NULL;
      *off_out = off + (int32_t)absolute;
   } else {
      *root_out = cur;
      *off_out = off;
   }
}

static bool
is_candidate(nir_intrinsic_instr *instr, struct coalesce_entry *entry)
{
   if (instr->def.num_components != 1 || instr->def.bit_size != 32)
      return false;
   if (nir_intrinsic_format(instr) != PIPE_FORMAT_R32_UINT)
      return false;
   if (nir_intrinsic_component(instr) != 0)
      return false;
   if (instr->src[1].ssa == NULL || instr->src[1].ssa->bit_size != 32)
      return false;

   entry->instr = instr;
   decompose_addr(instr->src[1].ssa, &entry->root, &entry->total_off);
   entry->total_off += (int64_t)nir_intrinsic_base(instr);
   return true;
}

static bool
group_matches(struct coalesce_group *g, nir_intrinsic_instr *instr,
              struct coalesce_entry *entry)
{
   if (!g->active)
      return false;
   if (entry->root != g->entries[0].root)
      return false;
   if (instr->src[0].ssa != g->resource_index)
      return false;
   if (nir_intrinsic_id_base(instr) != g->id_base)
      return false;
   if (nir_intrinsic_access(instr) != g->access)
      return false;
   if (nir_intrinsic_flags(instr) != g->flags)
      return false;
   if (entry->total_off != g->entries[g->count - 1].total_off + 4)
      return false;
   return true;
}

static void
group_start(struct coalesce_group *g, nir_intrinsic_instr *instr,
            struct coalesce_entry *entry)
{
   memset(g, 0, sizeof(*g));
   g->active = true;
   g->count = 1;
   g->entries[0] = *entry;
   g->resource_index = instr->src[0].ssa;
   g->id_base = nir_intrinsic_id_base(instr);
   g->access = nir_intrinsic_access(instr);
   g->flags = nir_intrinsic_flags(instr);
   g->base_field = nir_intrinsic_base(instr);
}

static bool
instr_is_reset(nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_buffer_resource_r600:
      case nir_intrinsic_load_texture_resource_r600:
      case nir_intrinsic_load_kcache_r600:
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_global_constant:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_hw_wave_id_r600:
      case nir_intrinsic_load_shader_engine_id_r600:
      case nir_intrinsic_mbcnt_amd:
      /* Shared memory traffic does not alias SSBOs, and the ncnn tiling
       * shaders interleave SSBO loads with shared stores; those must not
       * break a coalescing group. Barriers still reset (below, default). */
      case nir_intrinsic_load_local_shared_r600:
      case nir_intrinsic_store_local_shared_r600:
         return false;
      default:
         return true;
      }
   }
   if (instr->type == nir_instr_type_call)
      return true;
   return false;
}

static bool
flush_group(nir_builder *b, struct coalesce_group *g, unsigned *merge_count)
{
   if (!g->active || g->count < 2)
      return false;

   static enum pipe_format const vec_formats[4] = {
      PIPE_FORMAT_R32_UINT,
      PIPE_FORMAT_R32G32_UINT,
      PIPE_FORMAT_R32G32B32_UINT,
      PIPE_FORMAT_R32G32B32A32_UINT,
   };

   nir_intrinsic_instr *first = g->entries[0].instr;
   unsigned n = g->count;

   b->cursor = nir_before_instr(&first->instr);
   nir_def *vec = nir_load_buffer_resource_r600(b, n, 32, first->src[0].ssa,
                                                first->src[1].ssa,
                                                .access = g->access,
                                                .id_base = g->id_base,
                                                .base = g->base_field,
                                                .component = 0,
                                                .format = vec_formats[n - 1],
                                                .flags = g->flags,
                                                .mega_fetch_count_r600 = 0);

   for (unsigned i = 0; i < n; ++i) {
      nir_intrinsic_instr *old = g->entries[i].instr;
      b->cursor = nir_before_instr(&old->instr);
      nir_def *chan = nir_channels(b, vec, BITFIELD_BIT(i));
      nir_def_rewrite_uses(&old->def, chan);
   }
   for (unsigned i = 0; i < n; ++i)
      nir_instr_remove(&g->entries[i].instr->instr);

   *merge_count += n - 1;
   return true;
}

bool
terakan_nir_coalesce_buffer_loads(nir_shader *shader)
{
   bool progress = false;
   unsigned merge_count = 0;
   unsigned candidate_count = 0;

   nir_foreach_function(function, shader) {
      if (!function->impl)
         continue;
      nir_builder b;
      b = nir_builder_create(function->impl);

      nir_foreach_block(block, function->impl) {
         /* Up to four open groups so interleaved load streams (e.g. A and
          * B tiles in ncnn Gemm) can each accumulate their own run.
          * Flushing is deferred: removing instructions while walking the
          * block with the non-safe iterator would invalidate it (the
          * group flushed at count==4 contains the current instruction).
          * Completed groups are flushed only at points where every entry
          * precedes the iterator.
          */
         struct coalesce_group groups[4];
         memset(groups, 0, sizeof(groups));

         struct coalesce_group *done = NULL;
         unsigned done_count = 0, done_cap = 0;

         nir_foreach_instr(instr, block) {
            if (instr_is_reset(instr)) {
               for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i) {
                  if (!groups[i].active)
                     continue;
                  if (done_count == done_cap) {
                     done_cap = done_cap ? done_cap * 2 : 16;
                     done = realloc(done, done_cap * sizeof(*done));
                  }
                  done[done_count++] = groups[i];
                  groups[i].active = false;
               }
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_buffer_resource_r600)
               continue;

            struct coalesce_entry entry;
            if (getenv("TERAKAN_DEBUG_SSBO_COALESCE") != NULL)
               candidate_count++;
            if (!is_candidate(intr, &entry))
               continue;

            bool placed = false;
            for (unsigned i = 0; i < ARRAY_SIZE(groups) && !placed; ++i) {
               if (group_matches(&groups[i], intr, &entry) &&
                   groups[i].count < 4) {
                  groups[i].entries[groups[i].count++] = entry;
                  if (groups[i].count == 4) {
                     if (done_count >= 256) {
                        for (unsigned j = 0; j < done_count; ++j)
                           progress |= flush_group(&b, &done[j], &merge_count);
                        done_count = 0;
                     }
                     if (done_count == done_cap) {
                        done_cap = done_cap ? done_cap * 2 : 16;
                        done = realloc(done, done_cap * sizeof(*done));
                     }
                     done[done_count++] = groups[i];
                     groups[i].active = false;
                  }
                  placed = true;
               }
            }
            if (placed)
               continue;

            struct coalesce_group *slot = NULL;
            for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i) {
               if (!groups[i].active) {
                  slot = &groups[i];
                  break;
               }
            }
            if (slot == NULL) {
               if (done_count >= 256) {
                  for (unsigned j = 0; j < done_count; ++j)
                     progress |= flush_group(&b, &done[j], &merge_count);
                  done_count = 0;
               }
               if (done_count == done_cap) {
                  done_cap = done_cap ? done_cap * 2 : 16;
                  done = realloc(done, done_cap * sizeof(*done));
               }
               done[done_count++] = groups[0];
               slot = &groups[0];
            }
            group_start(slot, intr, &entry);
         }

         for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i) {
            if (!groups[i].active)
               continue;
            if (done_count == done_cap) {
               done_cap = done_cap ? done_cap * 2 : 16;
               done = realloc(done, done_cap * sizeof(*done));
            }
            done[done_count++] = groups[i];
         }
         for (unsigned j = 0; j < done_count; ++j)
            progress |= flush_group(&b, &done[j], &merge_count);
         free(done);
      }
   }

   if (getenv("TERAKAN_DEBUG_SSBO_COALESCE") != NULL)
      fprintf(stderr, "[terakan] ssbo coalesce: %u scalar loads merged, %u candidates seen\n",
              merge_count, candidate_count);

   return progress;
}
