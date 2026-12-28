# SPDX-License-Identifier: Apache-2.0
from abc import ABC

from ..context.sub_task import SubTaskBase


class SchedulerBase(ABC):
    def __init__(self):
        pass

    def next_task(self, tail_task: SubTaskBase) -> SubTaskBase:
        """
        readonly funtion

        :param tail_task: tail task in task list
        :type tail_task: SubTask
        :return: task to deal next, None means finish
        :rtype: SubTask
        """
        if tail_task is None or tail_task.is_finish():
            return None

        task = tail_task
        while True:
            if task.is_head_task() or task.check_input_ready():
                return task
            task = task.__pre_task__
