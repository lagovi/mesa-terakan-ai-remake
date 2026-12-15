/*
 * Copyright © 2026 Terakan contributors
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_builder.h"

bool terakan_nir_lower_subgroups(nir_shader * shader);
bool terakan_nir_lower_subgroup_invocation_id(nir_shader * shader, uint8_t subgroup_size);
bool terakan_nir_lower_ballot(nir_shader * shader, uint8_t subgroup_size);
bool terakan_nir_lower_read_invocation(nir_shader * shader, uint8_t subgroup_size);

static bool
terakan_nir_lower_subgroups_filter(nir_instr const * const instr, void const * const cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_subgroups: {
      /* These need the workgroup size, which only exists (non-variable) for compute. */
      nir_shader const * const shader = (nir_shader const *)cb_data;
      if (shader->info.stage != MESA_SHADER_COMPUTE || shader->info.workgroup_size_variable)
         return false;
      return true;
   }
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_first_invocation:
   case nir_intrinsic_elect:
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_ballot:
   case nir_intrinsic_inverse_ballot:
   case nir_intrinsic_ballot_bitfield_extract:
   case nir_intrinsic_ballot_bit_count_reduce:
   case nir_intrinsic_ballot_bit_count_inclusive:
   case nir_intrinsic_ballot_bit_count_exclusive:
   case nir_intrinsic_ballot_find_lsb:
   case nir_intrinsic_ballot_find_msb:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      return true;
   default:
      return false;
   }
}

static nir_def *
terakan_nir_singleton_ballot(nir_builder * const b, nir_def const * const def, nir_def * const bit)
{
   nir_def * components[NIR_MAX_VEC_COMPONENTS];
   components[0] = nir_b2iN(b, bit, def->bit_size);
   for (unsigned i = 1; i < def->num_components; ++i)
      components[i] = nir_imm_intN_t(b, 0, def->bit_size);
   return nir_vec(b, components, def->num_components);
}

static nir_def *
terakan_nir_singleton_ballot_bit(nir_builder * const b, nir_def * const ballot)
{
   return nir_i2b(b, nir_iand_imm(b, nir_channel(b, ballot, 0), 1));
}

static nir_def *
terakan_nir_subgroup_identity(nir_builder * const b, nir_intrinsic_instr const * const intrin)
{
   nir_op const reduction_op = (nir_op)nir_intrinsic_reduction_op(intrin);
   nir_const_value const identity = nir_alu_binop_identity(reduction_op, intrin->def.bit_size);
   /* One value per component: `nir_build_imm` reads as many as it is told there are, so handing it
    * a single one for a vector result reads past it. The identity is the same in every component.
    */
   nir_const_value identity_components[NIR_MAX_VEC_COMPONENTS];
   for (unsigned component = 0; component < intrin->def.num_components; ++component) {
      identity_components[component] = identity;
   }
   return nir_build_imm(b, intrin->def.num_components, intrin->def.bit_size, identity_components);
}

static nir_def *
terakan_nir_lower_subgroups_impl(nir_builder * const b, nir_instr * const instr,
                                 UNUSED void * const cb_data)
{
   nir_intrinsic_instr * const intrin = nir_instr_as_intrinsic(instr);

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      return nir_imm_int(b, 1);
   case nir_intrinsic_load_subgroup_id: {
      /* subgroupSize is 1, so every invocation forms its own subgroup, and the subgroup id
       * is the linear local invocation index. (The scalar index sysval itself is not
       * implemented by the backend, so compose it from the local invocation id vector.) */
      uint16_t const * const workgroup_size = b->shader->info.workgroup_size;
      nir_def * const local_id = nir_load_local_invocation_id(b);
      nir_def * subgroup_id = nir_channel(b, local_id, 0);
      subgroup_id = nir_iadd(
         b, subgroup_id,
         nir_imul_imm(b, nir_channel(b, local_id, 1), workgroup_size[0]));
      subgroup_id = nir_iadd(
         b, subgroup_id,
         nir_imul_imm(b, nir_channel(b, local_id, 2),
                      workgroup_size[0] * workgroup_size[1]));
      return subgroup_id;
   }
   case nir_intrinsic_load_num_subgroups: {
      /* subgroupSize is 1, so every invocation of the workgroup is its own subgroup. */
      uint16_t const * const workgroup_size = b->shader->info.workgroup_size;
      return nir_imm_int(b, workgroup_size[0] * workgroup_size[1] * workgroup_size[2]);
   }
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_first_invocation:
      return nir_imm_int(b, 0);

   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_le_mask:
      return terakan_nir_singleton_ballot(b, &intrin->def, nir_imm_true(b));
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
      return terakan_nir_singleton_ballot(b, &intrin->def, nir_imm_false(b));

   case nir_intrinsic_elect:
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_vote_ieq:
      return nir_imm_true(b);

   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
      return intrin->src[0].ssa;

   case nir_intrinsic_ballot:
      return terakan_nir_singleton_ballot(b, &intrin->def, intrin->src[0].ssa);
   case nir_intrinsic_inverse_ballot:
      return terakan_nir_singleton_ballot_bit(b, intrin->src[0].ssa);
   case nir_intrinsic_ballot_bit_count_reduce:
   case nir_intrinsic_ballot_bit_count_inclusive:
      return nir_b2iN(b, terakan_nir_singleton_ballot_bit(b, intrin->src[0].ssa),
                      intrin->def.bit_size);
   case nir_intrinsic_ballot_bitfield_extract:
      return terakan_nir_singleton_ballot_bit(b, intrin->src[0].ssa);
   case nir_intrinsic_ballot_bit_count_exclusive:
   case nir_intrinsic_ballot_find_lsb:
   case nir_intrinsic_ballot_find_msb:
      return nir_imm_intN_t(b, 0, intrin->def.bit_size);

   case nir_intrinsic_exclusive_scan:
      return terakan_nir_subgroup_identity(b, intrin);

   default:
      unreachable("unexpected singleton subgroup intrinsic");
   }
}

bool
terakan_nir_lower_subgroups(nir_shader * const shader)
{
   return nir_shader_lower_instructions(shader, terakan_nir_lower_subgroups_filter,
                                        terakan_nir_lower_subgroups_impl, shader);
}

/* The generic nir_lower_subgroups pass produces loads of the subgroup invocation
 * index, id and size that SFN cannot emit. For fixed-size compute workgroups
 * these are plain divisions of the linear local invocation index, composed
 * from the local invocation id vector like in the singleton pass above (the
 * scalar index system value is not implemented by the backend).
 */
struct terakan_nir_lower_subgroup_invocation_state {
   nir_shader const * shader;
   uint8_t subgroup_size;
};

static bool
terakan_nir_lower_subgroup_invocation_filter(nir_instr const * const instr,
                                             void const * const cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_shader const * const shader =
      ((struct terakan_nir_lower_subgroup_invocation_state const *)cb_data)->shader;
   if (shader->info.stage != MESA_SHADER_COMPUTE || shader->info.workgroup_size_variable)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_subgroup_size:
      return true;
   default:
      return false;
   }
}

static nir_def *
terakan_nir_lower_subgroup_invocation_impl(nir_builder * const b, nir_instr * const instr,
                                           void * const cb_data)
{
   nir_intrinsic_instr * const intrin = nir_instr_as_intrinsic(instr);
   uint8_t const subgroup_size =
      ((struct terakan_nir_lower_subgroup_invocation_state const *)cb_data)->subgroup_size;
   uint16_t const * const workgroup_size = b->shader->info.workgroup_size;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      return nir_imm_int(b, subgroup_size);
   case nir_intrinsic_load_num_subgroups:
      return nir_imm_int(b, workgroup_size[0] * workgroup_size[1] * workgroup_size[2] /
                               subgroup_size);
   default: {
      nir_def * const local_id = nir_load_local_invocation_id(b);
      nir_def * index = nir_channel(b, local_id, 0);
      index = nir_iadd(b, index,
                       nir_imul_imm(b, nir_channel(b, local_id, 1), workgroup_size[0]));
      index = nir_iadd(b, index,
                       nir_imul_imm(b, nir_channel(b, local_id, 2),
                                    workgroup_size[0] * workgroup_size[1]));
      if (intrin->intrinsic == nir_intrinsic_load_subgroup_invocation) {
         /* Subgroup sizes are powers of two. */
         return nir_iand_imm(b, index, subgroup_size - 1);
      }
      unsigned shift = 0;
      while ((1u << shift) < subgroup_size)
         shift++;
      return nir_ushr_imm(b, index, shift);
   }
   }
}

bool
terakan_nir_lower_subgroup_invocation_id(nir_shader * const shader,
                                         uint8_t const subgroup_size)
{
   struct terakan_nir_lower_subgroup_invocation_state const state = {
      .shader = shader,
      .subgroup_size = subgroup_size,
   };
   return nir_shader_lower_instructions(shader, terakan_nir_lower_subgroup_invocation_filter,
                                        terakan_nir_lower_subgroup_invocation_impl, &state);
}

/* SFN has no ballot instruction, and the generic nir_lower_subgroups pass
 * expects the backend to provide one. Lower ballot through shared memory:
 * every lane stores its predicate, lane 0 accumulates the mask words, and
 * every lane then loads them. Correctness first; the accumulation is an
 * unrolled loop executed by lane 0 only.
 */
struct terakan_nir_lower_ballot_state {
   nir_shader const * shader;
   uint8_t subgroup_size;
   bool initialized;
   unsigned vals_base;
   unsigned words_base;
};

static void
terakan_nir_ballot_barrier(nir_builder * const b, bool const acquire)
{
   /* Subgroup scope on purpose: a subgroup is exactly one wavefront on
    * Evergreen, and lanes of a wavefront execute in lockstep, so shared
    * stores by lanes are visible to later loads by the same wave without
    * a workgroup-wide GROUP_BARRIER. A workgroup barrier here deadlocks
    * whenever the subgroup operation sits under a wave-divergent branch
    * (e.g. ncnn reduction's stage 2 under `if (gl_SubgroupID == 0)`):
    * only one wave arrives, the others never do. SFN does not emit
    * GROUP_BARRIER for subgroup-scope barriers. */
   nir_barrier(b, .execution_scope = SCOPE_SUBGROUP,
               .memory_scope = SCOPE_SUBGROUP,
               .memory_semantics = acquire ? NIR_MEMORY_ACQUIRE : NIR_MEMORY_RELEASE,
               .memory_modes = nir_var_mem_shared);
}

static nir_def *
terakan_nir_lower_ballot_impl(nir_builder * const b, nir_instr * const instr,
                              void * const cb_data)
{
   nir_intrinsic_instr * const intrin = nir_instr_as_intrinsic(instr);
   struct terakan_nir_lower_ballot_state * const state =
      (struct terakan_nir_lower_ballot_state *)cb_data;
   uint8_t const subgroup_size = state->subgroup_size;
   unsigned const words_count = (subgroup_size + 31) / 32;

   if (!state->initialized) {
      /* Raw explicit shared accesses at absolute byte offsets, appended after
       * the shader's own shared variables (already explicit at this stage).
       * Grow the reported shared size; the compute pipeline reads it after
       * SFN compilation. */
      unsigned const base = align(b->shader->info.shared_size, 4u);
      state->vals_base = base;
      state->words_base = base + subgroup_size * 4u;
      b->shader->info.shared_size = state->words_base + words_count * 4u;
      state->initialized = true;
   }

   nir_def * const lane = nir_load_subgroup_invocation(b);
   nir_store_shared(b, nir_b2iN(b, intrin->src[0].ssa, 32),
                    nir_iadd_imm(b, nir_ishl_imm(b, lane, 2), state->vals_base));
   terakan_nir_ballot_barrier(b, false);
   terakan_nir_ballot_barrier(b, true);

   nir_if * const if_lane0 = nir_push_if(b, nir_ieq_imm(b, lane, 0));
   for (unsigned w = 0; w < words_count; w++) {
      nir_store_shared(b, nir_imm_int(b, 0), nir_imm_int(b, state->words_base + w * 4u));
   }
   for (unsigned i = 0; i < subgroup_size; i++) {
      nir_def * const v =
         nir_load_shared(b, 1, 32, nir_imm_int(b, state->vals_base + i * 4u));
      nir_def * const word_addr = nir_imm_int(b, state->words_base + (i / 32) * 4u);
      nir_store_shared(b, nir_ior(b, nir_load_shared(b, 1, 32, word_addr),
                                  nir_ishl_imm(b, v, i % 32)),
                       word_addr);
   }
   nir_pop_if(b, if_lane0);

   terakan_nir_ballot_barrier(b, false);
   terakan_nir_ballot_barrier(b, true);

   unsigned const comps = intrin->def.num_components;
   unsigned const bits = intrin->def.bit_size;
   nir_def *parts[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < comps; c++) {
      if (bits == 64) {
         nir_def *lo = 2 * c < words_count
                          ? nir_load_shared(b, 1, 32,
                                            nir_imm_int(b, state->words_base + 2 * c * 4u))
                          : nir_imm_int(b, 0);
         nir_def *hi = 2 * c + 1 < words_count
                          ? nir_load_shared(b, 1, 32,
                                            nir_imm_int(b, state->words_base + (2 * c + 1) * 4u))
                          : nir_imm_int(b, 0);
         parts[c] = nir_iadd(b, nir_u2u64(b, lo), nir_ishl_imm(b, nir_u2u64(b, hi), 32));
      } else {
         assert(bits == 32);
         parts[c] = c < words_count
                       ? nir_load_shared(b, 1, 32,
                                         nir_imm_int(b, state->words_base + c * 4u))
                       : nir_imm_int(b, 0);
      }
   }
   return comps == 1 ? parts[0] : nir_vec(b, parts, comps);
}

static bool
terakan_nir_lower_ballot_filter(nir_instr const * const instr, void const * const cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_shader const * const shader =
      ((struct terakan_nir_lower_ballot_state const *)cb_data)->shader;
   if (shader->info.stage != MESA_SHADER_COMPUTE || shader->info.workgroup_size_variable)
      return false;

   return nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_ballot;
}

bool
terakan_nir_lower_ballot(nir_shader * const shader, uint8_t const subgroup_size)
{
   struct terakan_nir_lower_ballot_state state = {
      .shader = shader,
      .subgroup_size = subgroup_size,
   };
   return nir_shader_lower_instructions(shader, terakan_nir_lower_ballot_filter,
                                        terakan_nir_lower_ballot_impl, &state);
}

/* read_invocation and the shuffle family (which the generic pass would
 * otherwise lower through loop/barrier sequences that hang SFN): store the
 * value words at the caller's lane slot, barrier, then load the words at
 * the source lane slot computed per intrinsic. One scratch region sized for
 * the widest value in the shader is appended to shared memory once.
 */
struct terakan_nir_lower_read_invocation_state {
   nir_shader const * shader;
   uint8_t subgroup_size;
   bool initialized;
   unsigned base;
   unsigned stride_words;
};

static nir_def *
terakan_nir_lower_read_invocation_impl(nir_builder * const b, nir_instr * const instr,
                                       void * const cb_data)
{
   nir_intrinsic_instr * const intrin = nir_instr_as_intrinsic(instr);
   struct terakan_nir_lower_read_invocation_state * const state =
      (struct terakan_nir_lower_read_invocation_state *)cb_data;
   unsigned const subgroup_size = state->subgroup_size;
   unsigned const comps = intrin->src[0].ssa->num_components;
   unsigned const bits = intrin->src[0].ssa->bit_size;
   unsigned const words_per_lane = comps * (bits / 32);

   if (!state->initialized) {
      unsigned const base = align(b->shader->info.shared_size, 4u);
      state->base = base;
      state->stride_words = words_per_lane;
      b->shader->info.shared_size = base + subgroup_size * words_per_lane * 4u;
      state->initialized = true;
   }
   assert(words_per_lane <= state->stride_words);

   nir_def * const lane = nir_load_subgroup_invocation(b);
   nir_def * const value = intrin->src[0].ssa;
   nir_def *words[NIR_MAX_VEC_COMPONENTS * 2];
   unsigned word_count = 0;
   for (unsigned c = 0; c < comps; c++) {
      nir_def * const comp = nir_channel(b, value, c);
      if (bits == 64) {
         words[word_count++] = nir_unpack_64_2x32_split_x(b, comp);
         words[word_count++] = nir_unpack_64_2x32_split_y(b, comp);
      } else {
         assert(bits == 32);
         words[word_count++] = comp;
      }
   }

   unsigned const byte_stride = state->stride_words * 4u;
   nir_def * const my_base = nir_iadd_imm(b, nir_imul_imm(b, lane, byte_stride), state->base);
   for (unsigned w = 0; w < word_count; w++) {
      nir_store_shared(b, words[w], nir_iadd_imm(b, my_base, w * 4u));
   }
   terakan_nir_ballot_barrier(b, false);
   terakan_nir_ballot_barrier(b, true);

   /* Source lane per intrinsic; out-of-range lanes are clamped below (the
    * source lane is undefined there per spec, clamping is a safe choice). */
   nir_def *src_lane_raw;
   switch (intrin->intrinsic) {
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_shuffle:
      src_lane_raw = intrin->src[1].ssa;
      break;
   case nir_intrinsic_shuffle_xor:
      src_lane_raw = nir_ixor(b, lane, intrin->src[1].ssa);
      break;
   case nir_intrinsic_shuffle_up:
      src_lane_raw = nir_bcsel(b, nir_ult(b, lane, intrin->src[1].ssa), lane,
                               nir_isub(b, lane, intrin->src[1].ssa));
      break;
   case nir_intrinsic_shuffle_down: {
      nir_def *const cand = nir_iadd(b, lane, intrin->src[1].ssa);
      src_lane_raw = nir_bcsel(b, nir_ult(b, cand, nir_imm_int(b, subgroup_size)), cand, lane);
      break;
   }
   case nir_intrinsic_rotate:
      src_lane_raw = nir_iand_imm(b, nir_iadd(b, lane, intrin->src[1].ssa), subgroup_size - 1);
      break;
   default:
      unreachable("unexpected read_invocation-family intrinsic");
   }
   nir_def * const src_lane = nir_iand_imm(b, src_lane_raw, subgroup_size - 1);
   nir_def * const src_base =
      nir_iadd_imm(b, nir_imul_imm(b, src_lane, byte_stride), state->base);
   nir_def *loaded[NIR_MAX_VEC_COMPONENTS * 2];
   for (unsigned w = 0; w < word_count; w++) {
      loaded[w] = nir_load_shared(b, 1, 32, nir_iadd_imm(b, src_base, w * 4u));
   }
   terakan_nir_ballot_barrier(b, false);
   terakan_nir_ballot_barrier(b, true);

   nir_def *parts[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < comps; c++) {
      if (bits == 64) {
         parts[c] = nir_pack_64_2x32_split(b, loaded[2 * c], loaded[2 * c + 1]);
      } else {
         parts[c] = loaded[c];
      }
   }
   return comps == 1 ? parts[0] : nir_vec(b, parts, comps);
}

static bool
terakan_nir_lower_read_invocation_filter(nir_instr const * const instr, void const * const cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_shader const * const shader =
      ((struct terakan_nir_lower_read_invocation_state const *)cb_data)->shader;
   if (shader->info.stage != MESA_SHADER_COMPUTE || shader->info.workgroup_size_variable)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
      return true;
   default:
      return false;
   }
}

bool
terakan_nir_lower_read_invocation(nir_shader * const shader, uint8_t const subgroup_size)
{
   struct terakan_nir_lower_read_invocation_state state = {
      .shader = shader,
      .subgroup_size = subgroup_size,
   };
   return nir_shader_lower_instructions(shader, terakan_nir_lower_read_invocation_filter,
                                        terakan_nir_lower_read_invocation_impl, &state);
}
