grasp = vericap_grasp("support")
result = vericap_place("support") if grasp["ok"] else grasp
