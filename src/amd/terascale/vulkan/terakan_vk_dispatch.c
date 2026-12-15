/*
 * Copyright © 2026 Terakan contributors
 */

#include "terakan_app_config_compute.h"
#include "terakan_barrier.h"
#include "terakan_bo.h"
#include "terakan_buffer.h"
#include "terakan_command_buffer.h"
#include "terakan_entrypoints.h"
#include "terakan_hw_config_shared.h"
#include "terakan_hw_config_sqk.h"
#include "terakan_push_constants.h"

#include "amd/terascale/common/terascale_wddm.h"
#include "gallium/drivers/r600/evergreend.h"
#include "gallium/drivers/r600/r600d_common.h"
#include "util/macros.h"
#include "vk_command_buffer.h"
#include "vk_pipeline.h"

#include <assert.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

VKAPI_ATTR void VKAPI_CALL
terakan_CmdBindPipeline(VkCommandBuffer const commandBuffer,
                        VkPipelineBindPoint const pipelineBindPoint, VkPipeline const pipeline)
{
   VK_FROM_HANDLE(vk_command_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline, pipe, pipeline);

   assert(pipe->bind_point == pipelineBindPoint);
   pipe->ops->cmd_bind(cmd_buffer, pipe);
}

static void
terakan_vk_emit_dispatch_start(struct terakan_gfx_command_writer * const command_writer,
                               uint32_t const base_group_x, uint32_t const base_group_y,
                               uint32_t const base_group_z)
{
   uint32_t * packet = terakan_gfx_command_writer_emit(
      command_writer, TERAKAN_GFX_COMMAND_WRITER_EMIT_CONTENTS_CONFIG, 2 + 3);
   if (unlikely(packet == NULL)) {
      return;
   }
   *packet++ = PKT3(PKT3_SET_CONFIG_REG, 3, 0);
   *packet++ = TERAKAN_CONFIG_REG_OFFSET(R_00899C_VGT_COMPUTE_START_X);
   *packet++ = base_group_x;
   *packet++ = base_group_y;
   *packet++ = base_group_z;
   terakan_gfx_command_writer_emit_done(command_writer, packet);
}

static void
terakan_vk_emit_dispatch_direct(struct terakan_gfx_command_writer * const command_writer,
                                uint32_t const group_count_x, uint32_t const group_count_y,
                                uint32_t const group_count_z)
{
   uint32_t * packet = terakan_gfx_command_writer_emit(
      command_writer, TERAKAN_GFX_COMMAND_WRITER_EMIT_CONTENTS_DISPATCH, 5);
   if (unlikely(packet == NULL)) {
      return;
   }
   *packet++ = PKT3(PKT3_DISPATCH_DIRECT, 3, 0) | TERAKAN_PACKET3_COMPUTE;
   *packet++ = group_count_x;
   *packet++ = group_count_y;
   *packet++ = group_count_z;
   *packet++ = 1; /* VGT_DISPATCH_INITIATOR = COMPUTE_SHADER_EN */
   terakan_gfx_command_writer_emit_done(command_writer, packet);
}

static void
terakan_vk_cmd_dispatch(VkCommandBuffer const commandBuffer, uint32_t const groupCountX,
                        uint32_t const groupCountY, uint32_t const groupCountZ,
                        uint32_t const baseGroupX, uint32_t const baseGroupY,
                        uint32_t const baseGroupZ)
{
   if (unlikely(groupCountX == 0 || groupCountY == 0 || groupCountZ == 0)) {
      return;
   }
   struct terakan_gfx_command_writer * const command_writer =
      terakan_command_buffer_from_handle(commandBuffer)->command_writer.gfx;

   if (getenv("TERAKAN_DEBUG_COMPUTE") != NULL) {
      fprintf(stderr,
              "[TERAKAN_COMPUTE] dispatch command=%p groups=%u,%u,%u base=%u,%u,%u\n",
              (void *)(uintptr_t)commandBuffer, groupCountX, groupCountY, groupCountZ, baseGroupX,
              baseGroupY, baseGroupZ);
   }
   uint64_t capture_dispatch_idx = UINT64_MAX;
   bool capture_in_range = false;
   {
      /* Diagnostic binary search: TERAKAN_DEBUG_SKIP_DISPATCH_FROM=N skips
       * every dispatch with global index >= N (0-based, process-wide). */
      static _Atomic uint64_t dispatch_index = 0;
      static int64_t skip_from = -2;
      if (skip_from == -2) {
         char const *from = getenv("TERAKAN_DEBUG_SKIP_DISPATCH_FROM");
         skip_from = from != NULL ? (int64_t)strtol(from, NULL, 10) : -1;
      }
      uint64_t idx = dispatch_index++;
      if (getenv("TERAKAN_DEBUG_PUSH") != NULL) {
         uint32_t const *pc =
            (uint32_t const *)(void *)command_writer->push_constants_state.app_constants;
         fprintf(stderr, "[TERAKAN_PUSH] dispatch=%llu pc0=%u pc1=%u pc2=%u pc3=%u pc4=%u\n",
                 (unsigned long long)idx, pc[0], pc[1], pc[2], pc[3], pc[4]);
      }
      {
         /* Extended in-situ capture: TERAKAN_DEBUG_DISPATCH_RANGE=lo:hi prints the
          * first 32 app push words (including stale words beyond the current push
          * extent) and every bound CS resource descriptor for dispatches in
          * [lo, hi]. Runs before the skip-from check, so the culprit dispatch
          * itself is captured even when it is skipped. */
         static int64_t cap_lo = -2, cap_hi = -2;
         if (cap_lo == -2) {
            cap_lo = cap_hi = -1;
            char const *range = getenv("TERAKAN_DEBUG_DISPATCH_RANGE");
            if (range != NULL) {
               char *end = NULL;
               cap_lo = strtoll(range, &end, 10);
               cap_hi = end != NULL && *end == ':' ? strtoll(end + 1, NULL, 10) : cap_lo;
            }
         }
         capture_dispatch_idx = idx;
         capture_in_range = cap_lo >= 0 && idx >= (uint64_t)cap_lo && idx <= (uint64_t)cap_hi;
         if (capture_in_range) {
            struct terakan_gfx_command_writer *writer = command_writer;
            uint32_t const *pc =
               (uint32_t const *)(void *)writer->push_constants_state.app_constants;
            struct terakan_command_buffer_indirect_buffer const *ib = writer->indirect_buffer;
            uint32_t const ib_off =
               ib != NULL
                  ? (uint32_t)(writer->indirect_buffer_append_ptr - ib->indirect_buffer)
                  : 0;
            uint32_t const ib_rem =
               ib != NULL ? (uint32_t)(writer->indirect_buffer_finalizer_prepend_ptr -
                                       writer->indirect_buffer_append_ptr)
                          : 0;
            fprintf(stderr,
                    "[TERAKAN_CAPTURE] dispatch=%llu extent=%u lds=%u waves=%u ib=%p iboff=%u "
                    "ibrem=%u pc=",
                    (unsigned long long)idx,
                    writer->push_constants_state.usage_compute.app_extent_bytes,
                    writer->app_config_compute.lds_dwords_, writer->app_config_compute.num_waves_,
                    (void const *)ib, ib_off, ib_rem);
            for (unsigned w = 0; w < 32; ++w)
               fprintf(stderr, "%s%u", w == 0 ? "" : " ", pc[w]);
            fprintf(stderr, "\n");
            struct terakan_hw_config_sqk const *sqk = &writer->hw_config_sqk;
            unsigned res_index;
            BITSET_FOREACH_SET (res_index, sqk->stages_[MESA_SHADER_COMPUTE].resources_bound,
                                TERAKAN_RESOURCE_HW_COUNT_PIXEL_COMPUTE) {
               struct terakan_hw_config_sqk_resource const *res = &sqk->resources_cs_[res_index];
               fprintf(stderr,
                       "[TERAKAN_CAPTURE] dispatch=%llu res=%u bo=%p bo_va=0x%" PRIx64
                       " bo_size=%" PRIu64 " desc=%08x %08x %08x %08x %08x %08x %08x %08x\n",
                       (unsigned long long)idx, res_index, (void const *)res->bo,
                       res->bo != NULL ? res->bo->va : 0, res->bo != NULL ? res->bo->size : 0,
                       res->descriptor.resource[0], res->descriptor.resource[1],
                       res->descriptor.resource[2], res->descriptor.resource[3],
                       res->descriptor.resource[4], res->descriptor.resource[5],
                       res->descriptor.resource[6], res->descriptor.resource[7]);
            }
         }
      }
      if (skip_from >= 0 && idx >= (uint64_t)skip_from) {
         if (idx == (uint64_t)skip_from)
            fprintf(stderr,
                    "[TERAKAN_COMPUTE] global dispatch skip-from armed at %lld\n",
                    (long long)skip_from);
         return;
      }
   }
   if (command_writer->app_config_compute.diagnostic_skip_occurrence_ >= 0 &&
       command_writer->app_config_compute.diagnostic_dispatch_counter_ != NULL) {
      uint32_t seen =
         (*command_writer->app_config_compute.diagnostic_dispatch_counter_)++;
      if ((int32_t)seen == command_writer->app_config_compute.diagnostic_skip_occurrence_) {
         fprintf(stderr,
                 "[TERAKAN_COMPUTE] dispatch occurrence %u skipped (diagnostic), groups=%u,%u,%u\n",
                 seen, groupCountX, groupCountY, groupCountZ);
         return;
      }
   }
   if (getenv("TERAKAN_DEBUG_SKIP_COMPUTE") != NULL ||
       command_writer->app_config_compute.diagnostic_skip_dispatch_) {
      if (getenv("TERAKAN_DEBUG_SKIP_COMPUTE_QUIET") == NULL) {
         fprintf(stderr,
                 "[TERAKAN_COMPUTE] dispatch skipped by %s diagnostic option, groups=%u,%u,%u\n",
                 command_writer->app_config_compute.diagnostic_skip_dispatch_ ? "targeted" : "global",
                 groupCountX, groupCountY, groupCountZ);
      }
      return;
   }

   if (getenv("TERAKAN_DEBUG_COMPUTE_SWITCH_ONLY") != NULL) {
      terakan_gfx_command_writer_split_for_draw_compute_switch(command_writer, true);
      terakan_hw_config_shared_compute_emit_modified(command_writer);
      return;
   }

   terakan_push_constants_set_num_workgroups(command_writer, groupCountX, groupCountY,
                                              groupCountZ);
   terakan_push_constants_set_base_workgroup(command_writer, baseGroupX, baseGroupY, baseGroupZ);
   terakan_gfx_command_writer_before_app_dispatch(command_writer);
   if (capture_in_range) {
      struct terakan_push_constants_state const *pc_state =
         &command_writer->push_constants_state;
      fprintf(stderr,
              "[TERAKAN_CAPTURE2] dispatch=%llu extent=%u driver=%08x app_written=%u\n",
              (unsigned long long)capture_dispatch_idx, pc_state->usage_compute.app_extent_bytes,
              pc_state->usage_compute.driver_constants,
              pc_state->allocation.app_up_to_date_bytes_written);
   }
   /* Diagnostic: exercise the complete graphics-to-compute state transition and descriptor
    * programming, but omit execution. Unlike TERAKAN_DEBUG_SKIP_COMPUTE this isolates transition
    * corruption from shader execution and storage writes. */
   if (getenv("TERAKAN_DEBUG_SKIP_COMPUTE_EXECUTE") != NULL) {
      terakan_app_config_draw_restore_cb_state_after_compute(command_writer);
      return;
   }
   /* Vulkan base group coordinates are added by the shader from driver constants. Keep the
    * hardware start at zero because Terascale's START semantics don't implement DispatchBase.
    */
   terakan_vk_emit_dispatch_start(command_writer, 0, 0, 0);
   terakan_vk_emit_dispatch_direct(command_writer, groupCountX, groupCountY, groupCountZ);

   /* Inter-dispatch visibility is requested by vkCmdPipelineBarrier. Switching back to graphics
    * performs a conservative RAT flush in split_for_draw_compute_switch. */
   terakan_app_config_draw_restore_cb_state_after_compute(command_writer);
}

VKAPI_ATTR void VKAPI_CALL
terakan_CmdDispatch(VkCommandBuffer const commandBuffer, uint32_t const groupCountX,
                    uint32_t const groupCountY, uint32_t const groupCountZ)
{
   terakan_vk_cmd_dispatch(commandBuffer, groupCountX, groupCountY, groupCountZ, 0, 0, 0);
}

VKAPI_ATTR void VKAPI_CALL
terakan_CmdDispatchBase(VkCommandBuffer const commandBuffer, uint32_t const baseGroupX,
                        uint32_t const baseGroupY, uint32_t const baseGroupZ,
                        uint32_t const groupCountX, uint32_t const groupCountY,
                        uint32_t const groupCountZ)
{
   terakan_vk_cmd_dispatch(commandBuffer, groupCountX, groupCountY, groupCountZ, baseGroupX,
                           baseGroupY, baseGroupZ);
}

VKAPI_ATTR void VKAPI_CALL
terakan_CmdDispatchBaseKHR(VkCommandBuffer const commandBuffer, uint32_t const baseGroupX,
                           uint32_t const baseGroupY, uint32_t const baseGroupZ,
                           uint32_t const groupCountX, uint32_t const groupCountY,
                           uint32_t const groupCountZ)
{
   terakan_CmdDispatchBase(commandBuffer, baseGroupX, baseGroupY, baseGroupZ, groupCountX,
                           groupCountY, groupCountZ);
}

VKAPI_ATTR void VKAPI_CALL
terakan_CmdDispatchIndirect(VkCommandBuffer const commandBuffer, VkBuffer const bufferHandle,
                            VkDeviceSize const offset)
{
   struct terakan_buffer const * const buffer = terakan_buffer_from_handle(bufferHandle);
   if (unlikely(buffer == NULL)) {
      return;
   }

   struct terakan_gfx_command_writer * const command_writer =
      terakan_command_buffer_from_handle(commandBuffer)->command_writer.gfx;

   if (offset + 12 > buffer->vk.size) {
      return;
   }

   uint32_t * mapping = terakan_bo_map((struct terakan_bo *)buffer->bo);
   if (unlikely(mapping == NULL)) {
      return;
   }
   uint32_t const * const params =
      (uint32_t const *)((char *)mapping + (buffer->va - buffer->bo->va + offset));
   uint32_t const grid_x = params[0];
   uint32_t const grid_y = params[1];
   uint32_t const grid_z = params[2];
   terakan_bo_unmap((struct terakan_bo *)buffer->bo);

   if (getenv("TERAKAN_DEBUG_COMPUTE") != NULL) {
      fprintf(stderr,
              "[TERAKAN_COMPUTE] dispatch_indirect command=%p buffer=%p offset=%" PRIu64
              " groups=%u,%u,%u\n",
              (void *)(uintptr_t)commandBuffer, (void *)(uintptr_t)bufferHandle, (uint64_t)offset,
              grid_x, grid_y, grid_z);
   }
   if (getenv("TERAKAN_DEBUG_SKIP_COMPUTE") != NULL ||
       command_writer->app_config_compute.diagnostic_skip_dispatch_) {
      if (getenv("TERAKAN_DEBUG_SKIP_COMPUTE_QUIET") == NULL) {
         fprintf(stderr,
                 "[TERAKAN_COMPUTE] dispatch_indirect skipped by %s diagnostic option, "
                 "groups=%u,%u,%u\n",
                 command_writer->app_config_compute.diagnostic_skip_dispatch_ ? "targeted" : "global",
                 grid_x, grid_y, grid_z);
      }
      return;
   }


   if (getenv("TERAKAN_DEBUG_COMPUTE_SWITCH_ONLY") != NULL) {
      terakan_gfx_command_writer_split_for_draw_compute_switch(command_writer, true);
      terakan_hw_config_shared_compute_emit_modified(command_writer);
      return;
   }

   if (grid_x == 0 || grid_y == 0 || grid_z == 0) {
      return;
   }

   terakan_push_constants_set_num_workgroups(command_writer, grid_x, grid_y, grid_z);
   terakan_push_constants_set_base_workgroup(command_writer, 0, 0, 0);
   terakan_gfx_command_writer_before_app_dispatch(command_writer);
   if (getenv("TERAKAN_DEBUG_SKIP_COMPUTE_EXECUTE") != NULL) {
      terakan_app_config_draw_restore_cb_state_after_compute(command_writer);
      return;
   }
   terakan_vk_emit_dispatch_start(command_writer, 0, 0, 0);
   terakan_vk_emit_dispatch_direct(command_writer, grid_x, grid_y, grid_z);

   /* See the direct-dispatch path above for visibility handling. */
   terakan_app_config_draw_restore_cb_state_after_compute(command_writer);
}
