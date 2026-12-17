def skill(centers, points, phase, suffix):
    """Rank candidate approach poses using the finger and palm volumes in the local TCP frame."""
    if phase != "approach" or not suffix:
        raise ValueError("an approach and suffix are required")
    crossing = 0
    palm = 0
    for pose in centers:
        mat = pose.as_matrix()
        for point in points:
            x = float(point[0]) - float(pose.position[0])
            y = float(point[1]) - float(pose.position[1])
            z = float(point[2]) - float(pose.position[2])
            if max(abs(x), abs(y), abs(z)) > 0.15:
                continue
            a, b, c = [x * mat[0][i] + y * mat[1][i] + z * mat[2][i] for i in range(3)]
            if abs(a) < 0.032 and abs(b) < 0.09 and -0.133 < c < -0.048:
                palm += 1
            if abs(a) < 0.016 and 0.032 < abs(b) < 0.058 and -0.051 < c < 0.008:
                crossing += 1
    return int(palm * 3 + crossing)
