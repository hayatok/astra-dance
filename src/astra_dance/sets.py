"""撮影処理は身長、床の基準点、正面方向から Blender の舞台を作成します。"""

import math
from itertools import pairwise


def settings(style="daylight"):
    """処理は舞台に対応する環境色、光量、色変換と影の設定値を新しい辞書で返します。"""
    if style == "daylight":
        color, strength = (0.74, 0.83, 1.0, 1.0), 0.21
    elif style == "runway":
        color, strength = (0.53, 0.645, 0.87, 1.0), 0.125
    else:
        raise ValueError(
            "撮影処理は舞台の種類を特定できません。担当者は daylight または runway を指定してください。"
        )
    return {
        "world_color": color,
        "world_strength": strength,
        "view_transform": "Khronos PBR Neutral",
        "look": "None",
        "exposure": -0.06,
        "shadow_ray_count": 4,
    }


def _coordinates(profile):
    try:
        if isinstance(profile["origin"], str) or isinstance(profile["front"], str):
            raise TypeError
        height = float(profile["height"])
        origin = tuple(map(float, profile["origin"]))
        x, y, z = map(float, profile["front"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "舞台の配置には身長、床の基準点と正面方向が必要です。担当者はリグ対応表を確認してください。"
        ) from exc
    if len(origin) != 3 or not all(map(math.isfinite, (*origin, height, x, y, z))) or height <= 0:
        raise ValueError("担当者は正の身長と有限の三次元座標をリグ対応表に指定してください。")
    length = math.hypot(x, y)
    if not 0 < length < math.inf:
        raise ValueError("担当者は正面方向に水平成分があるベクトルを指定してください。")
    return height, origin, (x / length, y / length, 0.0)


def _style(root):
    if getattr(root, "type", None) != "EMPTY" or root.get("astra_style") not in ("daylight", "runway"):
        raise ValueError("担当者は stage が返した舞台の親を指定してください。")
    return root["astra_style"]


def orient(root, profile, view=None):
    """処理は床の基準点の周りに舞台を回し、前の視点の回転を残さずに親を返します。"""
    from mathutils import Matrix, Vector

    _style(root)
    # 斜めの固定カメラは 32 度から人物を撮ります。処理は背景の帯が手や顔の後ろに入りにくい位置に舞台を寄せます。
    angle = {"three": math.radians(24), "side": math.pi / 2, "back": math.pi}.get(view, 0.0)
    if angle:
        pivot = Vector(profile["origin"])
        root.matrix_world = (
            Matrix.Translation(pivot) @ Matrix.Rotation(angle, 4, "Z") @ Matrix.Translation(-pivot)
        )
    else:
        root.matrix_world = Matrix.Identity(4)
    return root


def configure(root):
    """撮影処理は明示された舞台の環境を現在のシーンに適用し、専用の World を返します。"""
    import bpy

    scene = bpy.context.scene
    spec = settings(_style(root))
    if scene.objects.get(root.name) != root:
        raise ValueError("担当者は現在のシーンに追加した舞台の親を指定してください。")
    world = root.get("astra_world")
    if world is None:
        world = bpy.data.worlds.new(root.name + " | Environment")
        world.use_nodes = True
        background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
        background.inputs["Color"].default_value = spec["world_color"]
        background.inputs["Strength"].default_value = spec["world_strength"]
        root["astra_world"] = world
        # シーンの保存時に元の環境が未使用データとして消えないように、親が参照を保持します。
        if scene.world is not None:
            root["astra_previous_world"] = scene.world
    scene.world = world
    scene.view_settings.view_transform = spec["view_transform"]
    scene.view_settings.look = spec["look"]
    scene.view_settings.exposure = spec["exposure"]
    if scene.render.engine == "BLENDER_EEVEE":
        scene.eevee.shadow_ray_count = spec["shadow_ray_count"]
    return world


def stage(profile, view=None, style="daylight"):
    """処理は部材と照明を一つの親にまとめます。撮影側は必要に応じて configure で環境を設定します。"""
    settings(style)
    builder = _Builder(*_coordinates(profile), style)
    if style == "runway":
        _runway(builder)
    else:
        _daylight(builder)
    return orient(builder.root, profile, view)


class _Builder:
    """生成処理は各部材の寸法を身長に対する比率から Blender の座標に変換します。"""

    def __init__(self, height, origin, front, style):
        import bpy
        from mathutils import Matrix, Vector

        self.data = bpy.data
        self.height = height
        self.origin = Vector(origin)
        direction = Vector(front)
        up = Vector((0, 0, 1))
        self.basis = Matrix((up.cross(direction), -direction, up)).transposed()
        self.prefix = f"Astra {style.title()} | "
        collection = self.data.collections.new(self.prefix + "Set")
        bpy.context.scene.collection.children.link(collection)
        self.root = self.data.objects.new(collection.name, None)
        collection.objects.link(self.root)
        self.root.empty_display_size = height * 0.12
        self.root["astra_style"] = style
        self.groups = {}
        for tag, label in [
            ("base", "01 Floor and wall"),
            ("left", "02 West wing"),
            ("right", "03 East wing"),
            ("rear", "04 Gallery"),
            ("coral", "05 Red trim"),
            ("white", "06 White light"),
            ("key", "07 Performer lighting"),
            ("wash", "08 Architectural lighting"),
        ]:
            if tag == "rear" and style == "daylight":
                continue
            group = self.data.collections.new(self.prefix + label)
            group["astra_role"] = tag
            self.groups[tag] = group
            collection.children.link(group)

    def world(self, p):
        from mathutils import Vector

        return self.origin + self.height * (self.basis @ Vector(p))

    def object(self, tag, data, point):
        ob = self.data.objects.new(data.name, data)
        self.groups[tag].objects.link(ob)
        ob.parent = self.root
        ob.location = self.world(point)
        return ob

    def material(self, name, color, roughness, metal=0.0, spec=0.34, emit=0.0, grain=0.0):
        mat = self.data.materials.new(self.prefix + name)
        mat.use_nodes = True
        mat.diffuse_color = (*color, 1.0)
        tree = mat.node_tree
        bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = mat.diffuse_color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metal
        bsdf.inputs["Specular IOR Level"].default_value = spec
        if emit:
            bsdf.inputs["Emission Color"].default_value = mat.diffuse_color
            bsdf.inputs["Emission Strength"].default_value = emit
        if grain:
            coord = _node(tree, "ShaderNodeTexCoord", -1100, 0)
            noise = _node(tree, "ShaderNodeTexNoise", -870, 0)
            noise.inputs["Scale"].default_value = 118 / self.height
            noise.inputs["Detail"].default_value = 2.0
            noise.inputs["Roughness"].default_value = 0.57
            tree.links.new(coord.outputs["Object"], noise.inputs["Vector"])
            relief = _node(tree, "ShaderNodeBump", -560, -80)
            relief.inputs["Distance"].default_value = 0.00052 * self.height
            relief.inputs["Strength"].default_value = grain
            tree.links.new(noise.outputs["Fac"], relief.inputs["Height"])
            tree.links.new(relief.outputs["Normal"], bsdf.inputs["Normal"])
        return mat

    def mesh(self, tag, name, points, faces, mat, bevel=0.0, smooth=False):
        from mathutils import Vector

        data = self.data.meshes.new(self.prefix + name)
        # 担当者が部材を個別に回せるように、処理は床以外の各部材の原点をその中央に置きます。
        positions = [Vector(p) for p in points]
        center = Vector() if tag == "base" else sum(positions, Vector()) / len(positions)
        data.from_pydata([(p - center) * self.height for p in positions], [], faces)
        data.materials.append(mat)
        data.update()
        if smooth:
            for polygon in data.polygons:
                polygon.use_smooth = True
        ob = self.object(tag, data, center)
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = self.basis.to_quaternion()
        if bevel:
            mod = ob.modifiers.new("Rounded edges", "BEVEL")
            mod.width = bevel * self.height
            mod.segments = 5 if self.root["astra_style"] == "daylight" else 4
            mod.limit_method = "ANGLE"
            mod.angle_limit = 0.41
            mod.harden_normals = True
        return ob

    def lamp(self, tag, name, pos, aim, color, power, dims, shadow=False, gloss=1.0):
        light = self.data.lights.new(self.prefix + name, "AREA" if aim else "POINT")
        light.color = color
        # 処理は照射面積の変化に合わせて光量を身長の二乗に比例させます。
        light.energy = power * self.height**2
        light.use_shadow = shadow
        light.specular_factor = gloss
        ob = self.object(tag, light, pos)
        if aim:
            light.shape = "RECTANGLE"
            light.size = dims[0] * self.height
            light.size_y = dims[1] * self.height
            ob.rotation_euler = (self.world(aim) - ob.location).to_track_quat("-Z", "Y").to_euler()
        else:
            light.shadow_soft_size = dims * self.height
        if shadow:
            light.shadow_maximum_resolution = 0.001 * self.height

    def cove(self, section, width, mat):
        verts = [(x, y, z - 0.00012) for y, z in section for x in (-width, width)]
        faces = [(j, j + 1, j + 3, j + 2) for j in range(0, len(verts) - 2, 2)]
        self.mesh("base", "Coved floor", verts, faces, mat, smooth=True)


def _node(tree, kind, x, y):
    item = tree.nodes.new(kind)
    item.location = (x, y)
    return item


def _surface(builder, dark):
    """床材は部材の座標を使い、カメラの移動中も凹凸と色むらを同じ位置に保ちます。"""
    if dark:
        mat = builder.material("Graphite vinyl", (0.052, 0.060, 0.067), 0.49, 0.09, 0.19)
        grain, distance, scale, noise_roughness = 0.26, 0.00052, 118, 0.57
        roughness = (0.49, 0.82)
    else:
        mat = builder.material("Pale blue linoleum", (0.365, 0.411, 0.46), 0.31, 0.11, 0.5)
        grain, distance, scale, noise_roughness = 0.29, 0.00053, 136, 0.56
        roughness = (0.31, 0.79)
    tree = mat.node_tree
    bsdf = next(node for node in tree.nodes if node.type == "BSDF_PRINCIPLED")
    bsdf.location = (300, 220)
    next(node for node in tree.nodes if node.type == "OUTPUT_MATERIAL").location = (690, 220)
    link = tree.links.new
    coord = _node(tree, "ShaderNodeTexCoord", -1260, 300).outputs["Object"]
    xyz = _node(tree, "ShaderNodeSeparateXYZ", -1020, 335)
    link(coord, xyz.inputs[0])

    def ramp(y, low, high, start, end):
        node = _node(tree, "ShaderNodeMapRange", -770, y)
        node.interpolation_type = "SMOOTHERSTEP"
        node.inputs["From Min"].default_value = low * builder.height
        node.inputs["From Max"].default_value = high * builder.height
        node.inputs["To Min"].default_value = start
        node.inputs["To Max"].default_value = end
        link(xyz.outputs["Z"], node.inputs["Value"])
        return node.outputs["Result"]

    # 処理は曲面の上部で反射を広げ、光源の輪郭が髪の輪郭と重なる範囲を減らします。
    link(ramp(260, 0.01, 0.41 if dark else 0.38, *roughness), bsdf.inputs["Roughness"])
    noise = _node(tree, "ShaderNodeTexNoise", -770, -125)
    noise.inputs["Scale"].default_value = scale / builder.height
    noise.inputs["Detail"].default_value = 2.0
    noise.inputs["Roughness"].default_value = noise_roughness
    link(coord, noise.inputs["Vector"])
    bump = _node(tree, "ShaderNodeBump", -435, -130)
    bump.inputs["Distance"].default_value = distance * builder.height
    bump.inputs["Strength"].default_value = grain
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if dark:
        mix = _node(tree, "ShaderNodeMixRGB", -470, 590)
        mix.inputs[1].default_value = mat.diffuse_color
        mix.inputs[2].default_value = (0.147, 0.162, 0.19, 1.0)
        link(ramp(620, -0.072, 0.69, 0.0, 1.0), mix.inputs[0])
        variation = _node(tree, "ShaderNodeTexNoise", -1020, 1070)
        variation.inputs["Scale"].default_value = 47 / builder.height
        variation.inputs["Detail"].default_value = 2.9
        variation.inputs["Roughness"].default_value = 0.59
        link(coord, variation.inputs["Vector"])
        tone = _node(tree, "ShaderNodeMapRange", -690, 1080)
        tone.inputs["To Min"].default_value = 0.903
        tone.inputs["To Max"].default_value = 1.095
        link(variation.outputs["Fac"], tone.inputs["Value"])
        tint = _node(tree, "ShaderNodeMixRGB", -125, 680)
        tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 1.0
        link(mix.outputs[0], tint.inputs[1])
        link(tone.outputs["Result"], tint.inputs[2])
        link(tint.outputs[0], bsdf.inputs["Base Color"])
    return mat


def _daylight(builder):
    arc = [
        (2.72 + 1.15 * math.sin(a * math.pi / 88), 1.15 * (1.0 - math.cos(a * math.pi / 88)))
        for a in range(45)
    ]
    builder.cove([(-30, 0), (2.55, 0), *arc, (3.87, 1.34), (3.87, 16)], 30, _surface(builder, False))
    pearl = builder.material("Porcelain", (0.69, 0.755, 0.81), 0.31, 0.14, 0.5)
    silver = builder.material("Brushed aluminium", (0.48, 0.55, 0.64), 0.29, 0.67, 0.5)
    red = builder.material("Carmine lacquer", (0.68, 0.011, 0.041), 0.24, 0.30, 0.5)
    dark = builder.material("Oxblood", (0.23, 0.0025, 0.017), 0.33, 0.16, 0.5)
    led = builder.material("White diffuser", (0.90, 0.96, 1.0), 0.23, 0.04, 0.5, 3.7)

    def blade(name, x, y, width, depth, slant, yaw, mat, bevel=0.009):
        # 処理は各板を少し内側に向け、背景の奥行きと光の反射を変えます。
        section = [
            (-width * 0.5, -depth * 0.5),
            (width * 0.5, -depth * 0.5),
            (width * 0.5, depth * 0.5),
            (-width * 0.5, depth * 0.5),
        ]
        c, sn = math.cos(yaw), math.sin(yaw)
        points = [
            (x + slant * z + a * c - b * sn, y + a * sn + b * c, z) for z in (-0.05, 3.5) for a, b in section
        ]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), *((a, (a + 1) % 4, (a + 1) % 4 + 4, a + 4) for a in range(4))]
        tag = "white" if mat is led else "coral" if mat is red else "left" if x < 0 else "right"
        builder.mesh(tag, name, points, faces, mat, bevel)

    for side in (-1, 1):
        # 左右の板は同じ方向に傾きます。二つの奥行きに並ぶ格子はカメラが動くと異なる量だけ移動します。
        edge = -1.43 if side < 0 else 0.88
        slant = 0.47
        yaw = -side * 0.35
        rear = 0.48 if side < 0 else 0.0
        for k in range(5):
            blade(
                "Fins",
                edge + side * (rear + 0.10 + 0.09 * k),
                2.44 - 0.5 * rear - 0.078 * k,
                0.074,
                0.24,
                slant,
                yaw,
                pearl,
                0.005,
            )
        blade("Strip", edge + side * (rear + 0.14), 2.13 - 0.5 * rear, 0.028, 0.057, slant, yaw, led, 0.003)
        blade("Wall", edge + side * 0.74, 1.74, 0.66, 0.22, slant, yaw, pearl)
        blade("Inlay", edge + side * 0.43, 1.52, 0.12, 0.14, slant, yaw, dark, 0.006)
        blade("Ribbon", edge + side * 0.44, 1.44, 0.11, 0.105, slant, yaw, red, 0.004)
        blade("Lip", edge + side * 0.55, 1.38, 0.056, 0.14, slant, yaw, silver, 0.005)
        blade("Light", edge + side * 0.575, 1.295, 0.014, 0.051, slant, yaw, led, 0.003)
        blade("Baffle", edge + side * 0.98, 1.12, 0.47, 0.28, slant, yaw, pearl)
        blade("Panel", edge + side * 1.55, 0.96, 0.71, 0.34, slant, yaw, dark)

    builder.lamp(
        "key", "Key", (-0.43, -0.58, 1.82), (0.0, 0.0, 0.22), (1.0, 0.94, 0.90), 67.0, (0.71, 0.67), True
    )
    builder.lamp("key", "Fill", (1.35, -1.6, 1.34), (0.0, 0.45, 0.56), (0.77, 0.88, 1.0), 42.0, (1.45, 1.10))
    builder.lamp(
        "key", "Long backlight", (0.34, 2.35, 2.18), (0.0, 0.18, 0.04), (0.85, 0.94, 1.0), 80.0, (2.47, 0.51)
    )
    builder.lamp(
        "wash", "Wall wash", (-0.61, 1.75, 1.75), (0.0, 3.22, 0.32), (0.88, 0.95, 1.0), 56.0, (1.91, 0.84)
    )
    builder.lamp(
        "wash", "Left bounce", (-1.74, 1.65, 0.55), (-0.3, -0.27, 0.04), (1.0, 0.58, 0.65), 2.35, (0.16, 1.00)
    )
    builder.lamp(
        "wash", "Right bounce", (1.42, 1.65, 0.49), (0.35, -0.07, 0.04), (1.0, 0.62, 0.70), 2.35, (0.14, 0.86)
    )


def _runway(builder):
    from mathutils import Vector

    material, mesh, lamp = builder.material, builder.mesh, builder.lamp
    arc = [
        (1.14 + 2.05 * math.sin(a * math.pi / 144), 2.05 * (1.0 - math.cos(a * math.pi / 144)))
        for a in range(73)
    ]
    builder.cove([(-20, 0), (0.98, 0), *arc, (3.19, 2.3), (3.19, 7)], 12, _surface(builder, True))

    basalt = material("Black basalt", (0.018, 0.022, 0.031), 0.56, 0.08, 0.22, grain=0.16)
    soot = material("Charcoal", (0.034, 0.043, 0.056), 0.48, 0.16, 0.31, grain=0.12)
    dark = material("Recess", (0.009, 0.011, 0.016), 0.64, 0.08, 0.19)
    slate = material("Brushed graphite", (0.12, 0.135, 0.16), 0.32, 0.54, 0.40)
    inlay = material("Champagne steel", (0.38, 0.35, 0.30), 0.29, 0.72, 0.42)
    wine = material("Garnet", (0.17, 0.010, 0.014), 0.30, 0.37, 0.30)
    coral = material("Vermilion glass", (0.94, 0.043, 0.022), 0.30, 0.04, 0.14, 0.82)
    white = material("Frosted quartz", (0.88, 0.94, 1.0), 0.31, 0.01, 0.16, 1.45)

    def box(tag, name, center, dims, mat, bevel=0.003, yaw=0.0):
        x, y, z = center
        c, s = math.cos(yaw), math.sin(yaw)
        w, d, h = (edge * 0.5 for edge in dims)
        vertices = [
            (x + a * c - b * s, y + a * s + b * c, z + v)
            for v in (-h, h)
            for a, b in ((-w, -d), (w, -d), (w, d), (-w, d))
        ]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), *((a, (a + 1) % 4, (a + 1) % 4 + 4, a + 4) for a in range(4))]
        return mesh(tag, name, vertices, faces, mat, bevel)

    def profile_bar(tag, name, path, y, width, depth, mat, bevel=0.002, floor=False):
        # 処理は折れ点で左右の法線を平均し、各区間の幅を保って継ぎ目を閉じます。
        pts = [Vector(p) for p in path]
        vecs = [(b - a).normalized() for a, b in pairwise(pts)]
        verts, faces = [], [(3, 2, 1, 0)]
        for i, p in enumerate(pts):
            first, second = vecs[max(0, i - 1)], vecs[min(i, len(vecs) - 1)]
            v = (first + second) / (1.0 + first.dot(second))
            n = Vector((v.y, -v.x)) * (-1.0 if floor else 1.0)
            for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                q = p + n * (a * width * 0.5)
                off = y + b * depth * 0.5
                verts.append((q.x, q.y, off) if floor else (q.x, off, q.y))
            if i:
                j = (i - 1) * 4
                faces.extend((j + r, j + (r + 1) % 4, j + 4 + (r + 1) % 4, j + 4 + r) for r in range(4))
        faces.append(tuple(range(len(verts) - 4, len(verts))))
        ob = mesh(tag, name, verts, faces, mat, bevel, smooth=True)
        ob.data.set_sharp_from_angle(angle=0.39)
        return ob

    def facet(tag, name, outline, y, depth, mat, bevel=0.004):
        # 側面の輪郭は正面から見て反時計回りに指定します。
        count = len(outline)
        pts = [(x, t, z) for t in (y - depth * 0.5, y + depth * 0.5) for x, z in outline]
        faces = [tuple(range(count)), tuple(range(2 * count - 1, count - 1, -1))]
        for a in range(count):
            b = (a + 1) % count
            faces.append((a, a + count, b + count, b))
        return mesh(tag, name, pts, faces, mat, bevel)

    lamp(
        "key", "Softbox", (-0.33, -0.51, 1.88), (0.0, 0.0, 0.22), (1.0, 0.94, 0.90), 68.0, (0.71, 0.67), True
    )
    lamp(
        "key",
        "Front bounce",
        (1.40, -1.54, 1.34),
        (0.0, 0.0, 0.60),
        (0.72, 0.83, 1.0),
        24.0,
        (1.42, 0.98),
        gloss=0.58,
    )
    lamp(
        "key", "Rim", (0.40, 1.46, 1.88), (0.0, 0.0, 0.33), (0.86, 0.92, 1.0), 47.0, (1.50, 0.44), gloss=0.38
    )
    lamp(
        "wash",
        "Bounce",
        (-0.58, 1.07, 0.94),
        (-0.2, 2.02, 0.20),
        (0.75, 0.87, 1.0),
        13.0,
        (1.78, 0.40),
        gloss=0.22,
    )
    lamp(
        "wash",
        "Backdrop wash",
        (0.53, 1.88, 1.08),
        (0.05, 3.07, 0.69),
        (0.79, 0.88, 1.0),
        26.0,
        (1.71, 1.00),
        gloss=0.14,
    )

    # 二枚の斜めの袖壁を並べ、奥側の壁の返しから白い光が少し見えるようにします。
    facet(
        "left",
        "Hanging blade",
        [
            (-2.32, -0.04),
            (-1.36, -0.04),
            (-0.845, 1.16),
            (-0.312, 1.61),
            (0.920, 1.74),
            (0.92, 2.41),
            (-2.32, 2.41),
        ],
        1.005,
        0.385,
        basalt,
        0.008,
    )
    arr = [(-1.399, -0.03), (-0.880, 1.16), (-0.337, 1.64), (0.924, 1.774)]
    profile_bar("left", "Cut steel", arr, 0.775, 0.070, 0.094, slate, 0.004)
    profile_bar("left", "Cut inset", arr, 0.722, 0.036, 0.046, dark, 0.002)
    profile_bar("coral", "West trace", arr, 0.695, 0.010, 0.013, coral, 0.001)
    back = [(-1.334, -0.02), (-0.994, 1.27), (-0.548, 1.68), (0.97, 1.96)]
    profile_bar("left", "West return", back, 1.54, 0.183, 0.37, soot, 0.012)
    profile_bar("left", "Reveal seat", [(-1.222, 0.035), (-1.029, 0.679)], 1.248, 0.037, 0.051, dark, 0.003)
    profile_bar(
        "white", "Slotted reveal", [(-1.217, 0.05), (-1.035, 0.66)], 1.220, 0.008, 0.010, white, 0.001
    )
    for k in range(6):
        x = -1.355 - 0.109 * k
        profile_bar(
            "left",
            "West backing fins",
            [(x, -0.06), (x + 0.34, 1.33), (x + 1.17, 2.17)],
            1.86 - 0.095 * k,
            0.068,
            0.197,
            slate if k == 0 else soot,
            0.005,
        )
    for k in range(5):
        x = -1.542 - 0.155 * k
        profile_bar(
            "left",
            "Fluted entrance",
            [(x, -0.05), (x + 0.843, 1.858)],
            0.664 - 0.063 * k,
            0.098,
            0.129,
            soot,
            0.005,
        )
    box("left", "West foundation", (-2.9, 0.92, 1.14), (1.46, 1.7, 2.6), dark, 0.017, -0.10)

    # 段差を壁の根元に納め、中央の動線から離します。前縁には金属の見切りを入れます。
    for i in range(4):
        z = 0.081 + 0.087 * i
        x = 1.012 + 0.157 * i
        y = 1.063 - 0.127 * i
        depth = 1.55 - y
        box(
            "right",
            "East tier",
            (x + 0.66, y + depth * 0.5, z * 0.5 - 0.048),
            (1.32, depth, z + 0.054),
            soot,
            0.006,
        )
        box(
            "right",
            "Shadow joint",
            (x + 0.66, y + depth * 0.5, z - 0.017),
            (1.295, depth - 0.026, 0.015),
            dark,
            0.002,
        )
        box(
            "right",
            "Tier lip",
            (x + 0.66, y + depth * 0.5, z - 0.005),
            (1.34, depth + 0.026, 0.010),
            basalt,
            0.003,
        )
        box("right", "Metal nose", (x + 0.198, y - 0.013, z - 0.008), (0.397, 0.004, 0.004), inlay, 0.0006)
        if i in (0, 2):
            box(
                "white",
                "Inset glass",
                (x + 0.157, y + 0.009, z - 0.017),
                (0.278, 0.008, 0.005),
                white,
                0.0006,
            )
    box("right", "East blind", (2.62, 1.694, 1.27), (1.42, 0.47, 2.77), basalt, 0.018)
    right_slate = material("Honed stone", (0.125, 0.146, 0.185), 0.51, 0.22, 0.29, grain=0.12)
    facet(
        "right",
        "Splayed reveal",
        [(1.382, -0.04), (1.645, -0.04), (1.87, 2.59), (1.47, 2.59)],
        1.57,
        0.39,
        right_slate,
        0.012,
    )
    for j in range(9):
        x = 1.596 + 0.077 * j
        y = 1.44 - 0.072 * j
        box("right", "Fins", (x, y, 1.25), (0.041, 0.17, 2.61), slate if j % 4 == 0 else soot, 0.005, 0.41)
    box("right", "Channel", (1.556, 1.299, 1.27), (0.058, 0.183, 2.73), soot, 0.006)
    box("white", "Cove", (1.548, 1.195, 1.27), (0.008, 0.013, 2.75), white, 0.001)
    box("right", "East corner", (2.49, 1.02, 1.23), (1.43, 1.32, 2.74), soot, 0.021, -0.035)
    box("right", "Front post", (1.481, 0.729, 1.22), (0.165, 0.17, 2.68), basalt, 0.008)
    box("right", "Folded return", (1.813, 0.893, 1.21), (0.739, 0.22, 2.66), soot, 0.008)
    box("right", "Column support", (1.812, 0.679, 0.171), (0.812, 0.168, 0.411), basalt, 0.008)
    ret = [(1.435, 2.594), (1.435, 0.202), (1.483, 0.154), (2.078, 0.154)]
    profile_bar("right", "Steel edge", ret, 0.616, 0.051, 0.05, wine, 0.002)
    profile_bar("coral", "Coral pillar", ret, 0.584, 0.009, 0.015, coral, 0.001)

    # 正面に向かって広がる床の線は通路と両側の建築の境目を示します。
    for i, label in [(-1.0, "West"), (1.0, "East")]:
        profile_bar(
            "rear",
            label + " board",
            [(i * 1.87, -1.94), (i * 1.252, 1.58)],
            0.001,
            0.51,
            0.0036,
            basalt,
            0.0008,
            True,
        )
        profile_bar(
            "rear",
            label + " bead",
            [(i * 1.61, -1.94), (i * 0.992, 1.58)],
            0.0015,
            0.019,
            0.0045,
            slate,
            0.0012,
            True,
        )
        profile_bar(
            "rear",
            label + " steel",
            [(i * 1.593, -1.94), (i * 0.975, 1.58)],
            0.0012,
            0.003,
            0.0031,
            inlay,
            0.0004,
            True,
        )
        for k in range(4):
            y = 0.18 + 0.218 * k
            x = i * (1.347 - 0.17556 * y)
            box("rear", label + " grate", (x, y, 0.003), (0.164, 0.007, 0.003), dark, 0.0003, 0.175 * i)

    # 処理は足元に球状の光源を置き、近くの床に面光源の境界が映るのを防ぎます。
    def glow(name, pos, power, size, tint):
        lamp("wash", name, pos, None, tint, power, size, gloss=0.40)

    glow("West inset", (-1.31, 0.613, 0.164), 3.11, 0.156, (1.0, 0.059, 0.033))
    glow("East inset", (1.490, 0.496, 0.17), 1.99, 0.156, (1.0, 0.077, 0.072))
    lamp(
        "wash",
        "West spill",
        (-1.03, -0.076, 1.19),
        (-1.54, 0.91, 0.70),
        (1.0, 0.027, 0.022),
        7.4,
        (0.30, 1.29),
        gloss=0.48,
    )
    lamp(
        "wash",
        "West slot",
        (-0.91, 0.83, 0.68),
        (-1.39, 1.49, 0.56),
        (0.80, 0.90, 1.0),
        1.66,
        (0.15, 1.05),
        gloss=0.32,
    )
    lamp(
        "wash",
        "Low graze",
        (1.12, 0.25, 0.81),
        (1.32, 2.49, 0.64),
        (0.75, 0.86, 1.0),
        16.99,
        (1.64, 0.98),
        gloss=0.11,
    )
    lamp(
        "wash",
        "East bounce",
        (1.02, 0.60, 1.21),
        (1.832, 1.65, 0.94),
        (0.87, 0.91, 1.0),
        2.1,
        (0.41, 1.46),
        gloss=0.20,
    )
    lamp(
        "wash",
        "Red spill",
        (1.68, 0.075, 1.07),
        (1.62, 1.12, 0.70),
        (1.0, 0.049, 0.021),
        3.2,
        (0.25, 1.37),
        gloss=0.17,
    )
