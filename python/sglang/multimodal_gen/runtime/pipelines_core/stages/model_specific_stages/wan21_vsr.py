# SPDX-License-Identifier: Apache-2.0
"""Native executor boundaries for continuous Wan2.1 restoration."""

from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage


class Wan21VSRPrepareStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_state"].prepare()
        return batch


class Wan21VSRReadStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_state"].read_pixels()
        return batch


class Wan21VSREncodeStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_state"].encode_lq()
        return batch


class Wan21VSRConditionStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_state"].condition()
        return batch


class Wan21VSRDenoiseStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_state"].denoise()
        return batch


class Wan21VSRDecodeStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_state"].decode()
        return batch


class Wan21VSRWriteStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_state"].write_output()
        return batch


class Wan21VSRFinalizeStage(PipelineStage):
    def forward(self, batch, server_args):
        batch.extra["wan21_result"] = batch.extra["wan21_state"].finalize()
        return batch
