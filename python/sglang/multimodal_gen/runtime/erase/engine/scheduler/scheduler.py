# SPDX-License-Identifier: Apache-2.0
from ..base.scheduler.scheduler import SchedulerBase
from ..context.erase_sub_task import EraseSubTask


class EraseScheduler(SchedulerBase):
    def __init__(self):
        super().__init__()

    def next_task(self, tail_task: EraseSubTask) -> EraseSubTask:
        """
        readonly funtion

        :param tail_task: tail task in task list
        :type tail_task: SubTask
        :return: task to deal next, None means finish
        :rtype: SubTask
        """
        return super().next_task(tail_task=tail_task)
