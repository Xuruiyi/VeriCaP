grasp = vericap_grasp("support", probe="external_open")
if grasp["ok"]:
    open_gripper()
result = vericap_place("support")
