import requests
from loguru import logger


class TaskExecutor:
    def __init__(self, url="http://127.0.0.1:8800"):
        response = requests.get(f"{url}/env")
        self.object_map = response.json().get("objects", [])
        self.url = url

    def _make_task_sequence(self, task_outputs):
        task_sequence = []

        for task_output in task_outputs:
            subgoal = task_output.get("subgoal", None)
            tasks = task_output.get("tasks", None)
            if subgoal is None or tasks is None:
                raise ValueError("Invalid task output format.")
            logger.info(f"Subgoal: {subgoal}")
            logger.info(f"Tasks: {tasks}")
            for task in tasks:
                task_sequence.append(task)

        return task_sequence

    def _run(self, code: str) -> bool:
        # 시뮬레이터는 RESULT 딕셔너리만 돌려주므로, 성공 여부를 RESULT["ok"]에 담아 확인한다.
        # 예외가 나면 RESULT가 비어 오므로 ok 키가 없으면 실패로 본다.
        payload = {"action": {"type": "run_code", "payload": {"code": code}}}
        response = requests.post(f"{self.url}/send_action", json=payload)
        result = response.json().get("result") or {}
        logger.info(f"Simulator result: {result}")
        return bool(result.get("ok"))

    def _go_to_object(self, target):
        # 경로가 없으면(None) 실패로 처리
        return self._run(f"""
path = plan_mobile_path({target["pos"]})
RESULT["ok"] = path is not None and follow_mobile_path(path)
""")

    def _pick_object(self, target):
        return self._run(f'RESULT["ok"] = pick_object({target["pos"]}, 0.1, 0.2)')

    def _place_object(self, target):
        return self._run(f'RESULT["ok"] = place_object({target["pos"]}, 0.1, 0.2)')

    def execute(self, task_outputs):
        task_sequence = self._make_task_sequence(task_outputs)
        logger.info("Executing task sequence:")

        skills = {
            "GoToObject": self._go_to_object,
            "PickObject": self._pick_object,
            "PlaceObject": self._place_object,
        }

        results = []
        failed = False
        for task in task_sequence:
            task_result = task.copy()
            if failed:
                # 앞 단계가 실패하면 이후 단계는 실행하지 않는다 (집지 못한 물체를 놓는 동작 방지)
                task_result["result"] = "Skipped"
                results.append(task_result)
                continue
            logger.info(f"Executing task: {task}")
            if task["skill"] not in skills:
                raise ValueError(f"Unknown skill: {task['skill']}")
            target = self.object_map[task["target"]]
            ok = skills[task["skill"]](target)
            task_result["result"] = "Ok" if ok else "Failed"
            results.append(task_result)
            failed = not ok

        logger.info(f"Task sequence execution {'failed' if failed else 'completed'}.")
        return results
