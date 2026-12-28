# SPDX-License-Identifier: Apache-2.0
from ..base.context.sub_task import SubTaskBase
from .share_runtime import EraseShareRuntime


class SubTask(SubTaskBase):
    def __init__(
        self,
        share_runtime: EraseShareRuntime,
        scenes: list[tuple[int]] | str | None = None,
        task_index: int = -1,
        pre_task: "SubTask" = None,
        next_task: "SubTask" = None,
    ):
        super().__init__(
            share_runtime=share_runtime,
            scenes=scenes,
            task_index=task_index,
            pre_task=pre_task,
            next_task=next_task,
        )
        print(f"task-{self.task_index} load scenes={self.__scenes__}")

    @property
    def share_runtime(self) -> EraseShareRuntime:
        return super().share_runtime
