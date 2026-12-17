grasp = vericap_grasp("table")
result = vericap_place("table") if grasp["ok"] else grasp
