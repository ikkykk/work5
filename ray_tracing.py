import taichi as ti

ti.init(arch=ti.gpu)

WIDTH = 800
HEIGHT = 600

image = ti.Vector.field(3, dtype=ti.f32, shape=(WIDTH, HEIGHT))

EPS = 1e-4
INF = 1e10

light_pos = ti.Vector.field(3, dtype=ti.f32, shape=())
max_bounces = ti.field(dtype=ti.i32, shape=())

light_pos[None] = [5.0, 5.0, 5.0]
max_bounces[None] = 3

@ti.func
def sphere_intersect(ro, rd, center, radius):
    oc = ro - center
    a = rd.dot(rd)
    b = 2.0 * oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    discriminant = b * b - 4 * a * c
    t = INF
    if discriminant >= 0:
        sqrt_d = ti.sqrt(discriminant)
        t1 = (-b - sqrt_d) / (2 * a)
        t2 = (-b + sqrt_d) / (2 * a)
        if t1 > EPS:
            t = t1
        elif t2 > EPS:
            t = t2
    return t

@ti.func
def plane_intersect(ro, rd, y_pos):
    t = INF
    if abs(rd.y) > EPS:
        t = (y_pos - ro.y) / rd.y
        if t < EPS:
            t = INF
    return t

@ti.func
def get_normal(pos, mat_id):
    normal = ti.Vector([0.0, 0.0, 0.0])
    if mat_id == 0:
        normal = ti.Vector([0.0, 1.0, 0.0])
    elif mat_id == 1:
        normal = (pos - ti.Vector([-1.5, 0.0, 0.0])).normalized()
    elif mat_id == 2:
        normal = (pos - ti.Vector([1.5, 0.0, 0.0])).normalized()
    return normal

@ti.func
def get_color(pos, mat_id):
    color = ti.Vector([0.0, 0.0, 0.0])
    if mat_id == 0:
        checker = (ti.floor(pos.x) + ti.floor(pos.z)) % 2
        if checker == 0:
            color = ti.Vector([1.0, 1.0, 1.0])
        else:
            color = ti.Vector([0.2, 0.2, 0.2])
    elif mat_id == 1:
        color = ti.Vector([1.0, 0.2, 0.2])
    elif mat_id == 2:
        color = ti.Vector([0.8, 0.8, 0.8])
    return color

@ti.func
def closest_intersection(ro, rd):
    min_t = INF
    mat_id = -1
    
    t_plane = plane_intersect(ro, rd, -1.0)
    if t_plane < min_t:
        min_t = t_plane
        mat_id = 0
    
    t_sphere1 = sphere_intersect(ro, rd, ti.Vector([-1.5, 0.0, 0.0]), 1.0)
    if t_sphere1 < min_t:
        min_t = t_sphere1
        mat_id = 1
    
    t_sphere2 = sphere_intersect(ro, rd, ti.Vector([1.5, 0.0, 0.0]), 1.0)
    if t_sphere2 < min_t:
        min_t = t_sphere2
        mat_id = 2
    
    pos = ro + rd * min_t
    return min_t, mat_id, pos

@ti.func
def shadow_test(pos, normal):
    light_dir = (light_pos[None] - pos).normalized()
    ro = pos + normal * EPS
    t, mat_id, _ = closest_intersection(ro, light_dir)
    light_dist = (light_pos[None] - pos).norm()
    is_in_shadow = t < light_dist
    return is_in_shadow

@ti.func
def phong_shading(pos, normal, mat_id):
    color = get_color(pos, mat_id)
    
    light_dir = (light_pos[None] - pos).normalized()
    view_dir = -pos.normalized()
    reflect_dir = 2 * normal.dot(light_dir) * normal - light_dir
    
    ambient = 0.1 * color
    diffuse = 0.7 * color * max(normal.dot(light_dir), 0.0)
    specular = 0.2 * ti.Vector([1.0, 1.0, 1.0]) * pow(max(view_dir.dot(reflect_dir), 0.0), 32)
    
    return ambient + diffuse + specular

@ti.kernel
def render():
    for i, j in image:
        u = (i + 0.5) / WIDTH
        v = (j + 0.5) / HEIGHT
        
        ro = ti.Vector([0.0, 0.0, 5.0])
        rd = ti.Vector([(u - 0.5) * 2 * (WIDTH / HEIGHT), (v - 0.5) * 2, -1.0]).normalized()
        
        final_color = ti.Vector([0.0, 0.0, 0.0])
        throughput = 1.0
        
        for bounce in range(max_bounces[None]):
            t, mat_id, pos = closest_intersection(ro, rd)
            
            if mat_id == -1:
                break
            
            normal = get_normal(pos, mat_id)
            
            if mat_id == 0 or mat_id == 1:
                if not shadow_test(pos, normal):
                    shading_color = phong_shading(pos, normal, mat_id)
                    final_color += throughput * shading_color
                else:
                    ambient = 0.1 * get_color(pos, mat_id)
                    final_color += throughput * ambient
                break
            elif mat_id == 2:
                rd = 2 * normal.dot(-rd) * normal + rd
                rd = rd.normalized()
                ro = pos + normal * EPS
                throughput *= 0.8
    
        image[i, j] = final_color

window = ti.ui.Window("Ray Tracing", (WIDTH, HEIGHT))
canvas = window.get_canvas()

while window.running:
    render()
    canvas.set_image(image)
    
    window.GUI.begin("Controls", 0.05, 0.05, 0.2, 0.3)
    light_pos[None][0] = window.GUI.slider_float("Light X", light_pos[None][0], -10.0, 10.0)
    light_pos[None][1] = window.GUI.slider_float("Light Y", light_pos[None][1], 0.1, 10.0)
    light_pos[None][2] = window.GUI.slider_float("Light Z", light_pos[None][2], -10.0, 10.0)
    max_bounces[None] = window.GUI.slider_int("Max Bounces", max_bounces[None], 1, 5)
    window.GUI.end()
    
    window.show()