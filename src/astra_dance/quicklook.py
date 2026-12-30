"""Blender のバックグラウンド処理がリグに追従する形状を簡易描画します。"""

import struct
import zlib
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

_SUMMARY = (
    "簡易描画はリグに従うメッシュだけを固定背景に表示します。処理は細分化と厚み付けを省き、"
    "足元に目安の影を置きます。担当者は輪郭、実際の床との接触、背景、照明を EEVEE で確認してください。"
)
_COLORS = (
    "簡易描画は最初に取得した画像、頂点色または材質の基本色を固定して使います。"
    "処理は半透明、複雑な材質、頂点の並びや色の変化を再現しません。担当者は最終色と形状を EEVEE で確認してください。"
)
_GEOMETRY = "簡易描画は頂点数や面数が変化する形状を追えません。担当者は --engine eevee で再実行してください。"
_NO_GPU = (
    "Blender は簡易描画用の GPU を初期化できません。担当者は --engine eevee、"
    "またはモデルを指定しない骨格プレビューを使ってください。"
)


def _warn(opts, message):
    warnings = opts.setdefault("warnings", [])
    if message not in warnings:
        warnings.append(message)


def _todo(cameras, opts):
    folder = Path(opts["folder"])
    for frame in dict.fromkeys(opts["frames"]):
        jobs = []
        for view, camera in cameras.items():
            path = folder / f"{view}-{frame:06d}.png"
            if not path.is_file():
                jobs.append((camera, path))
        if jobs:
            yield frame, jobs


def _save(path, pixels):
    """保存処理は GPU が返す下端始まりの画素列を上下反転して PNG に変換します。"""

    def chunk(kind, payload):
        packet = kind + payload
        return struct.pack(">I", len(payload)) + packet + struct.pack(">I", zlib.crc32(packet))

    height, width, _ = pixels.shape
    scan = np.empty((height, width * 4 + 1), dtype=np.uint8)
    scan[:, 0] = 0
    scan[:, 1:] = pixels[::-1].reshape(height, -1)
    header = chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0))
    data = b"\x89PNG\r\n\x1a\n" + header + chunk(b"IDAT", zlib.compress(scan, 1)) + chunk(b"IEND", b"")
    try:
        with path.open("xb") as target:
            target.write(data)
    except FileExistsError:
        return 0
    return 1


def _subject(obj, rig):
    if obj.type != "MESH" or obj.hide_render or obj.hide_viewport:
        return False
    if obj.find_armature() == rig:
        return True
    parent = obj.parent
    while parent:
        if parent == rig:
            return True
        parent = parent.parent
    return False


def _base_color(material):
    if material and material.node_tree:
        for node in material.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                return node.inputs["Base Color"]
    return None


def _diffuse(material):
    base = _base_color(material)
    if base is not None and not base.is_linked:
        return base.default_value
    return material.diffuse_color if material else (0.72, 0.72, 0.72, 1.0)


def _texture(mesh):
    if len(mesh.materials) != 1 or not mesh.uv_layers.active:
        return None
    base = _base_color(mesh.materials[0])
    if base is None or not base.is_linked:
        return None
    source = base.links[0].from_node
    if (
        source.type == "TEX_IMAGE"
        and source.image
        and source.image.source == "FILE"
        and all(source.image.size)
    ):
        return source.image, source.interpolation == "Closest"
    return None


def _color_layer(mesh):
    layers = mesh.color_attributes
    index = layers.render_color_index
    return layers[index] if 0 <= index < len(layers) else layers.active_color


def _corners(mesh, texture):
    layer = _color_layer(mesh)
    return bool(texture or (layer and layer.domain == "CORNER") or (not layer and len(mesh.materials) > 1))


def _paint(mesh, out, texture):
    # 色の第 4 成分は、描画処理が頂点色の濃淡を保つかどうかを示します。
    layer = _color_layer(mesh)
    if texture:
        uv = np.empty((len(out), 2), np.float32)
        mesh.uv_layers.active.uv.foreach_get("vector", uv.ravel())
        out[:, :2] = uv
        out[:, 2:] = 0.0
    elif layer:
        layer.data.foreach_get("color", out.ravel())
    elif len(mesh.materials) > 1:
        palette = np.array([_diffuse(mat) for mat in mesh.materials], np.float32)
        slots = np.empty(len(mesh.polygons), np.int32)
        counts = np.empty_like(slots)
        mesh.polygons.foreach_get("material_index", slots)
        mesh.polygons.foreach_get("loop_total", counts)
        out[:] = np.repeat(palette[slots.clip(0, len(palette) - 1)], counts, axis=0)
    else:
        out[:] = _diffuse(mesh.materials[0] if mesh.materials else None)
    out[:, 3] = float(bool(layer) and not texture)


def _format(gpu, name, size):
    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id=name, comp_type="F32", len=size, fetch_mode="FLOAT")
    return fmt


class _Group:
    """描画処理は共通の座標系を持つメッシュをまとめ、毎回の GPU 転送回数を抑えます。"""

    def __init__(self, gpu, objects, graph, texture):
        self.texture = gpu.texture.from_image(texture[0]) if texture else None
        self.kind = "nearest" if texture and texture[1] else "image" if texture else "color"
        meshes = [obj.evaluated_get(graph).data for obj in objects]
        sizes = [len(m.loops) if _corners(m, texture) else len(m.vertices) for m in meshes]
        total = sum(sizes)
        self.coords = np.empty((total, 3), np.float32)
        colors = np.empty((total, 4), np.float32)
        indices = np.empty((sum(len(m.loop_triangles) for m in meshes), 3), np.int32)
        self.parts = []
        start = first = 0
        for obj, mesh, count in zip(objects, meshes, sizes):
            faces = len(mesh.loop_triangles)
            view = self.coords[start : start + count]
            _paint(mesh, colors[start : start + count], texture)
            vertices = view
            corners = None
            if _corners(mesh, texture):
                corners = np.empty(count, np.int32)
                mesh.loops.foreach_get("vertex_index", corners)
                vertices = np.empty((len(mesh.vertices), 3), np.float32)
            tris = indices[first : first + faces]
            mesh.loop_triangles.foreach_get("loops" if corners is not None else "vertices", tris.ravel())
            tris += start
            self.parts.append((obj, vertices, view, corners, len(mesh.polygons), len(mesh.loops)))
            first += faces
            start += count
        self.colors = gpu.types.GPUVertBuf(format=_format(gpu, "color_uv", 4), len=total)
        self.colors.attr_fill(id=0, data=colors)
        self.fmt = _format(gpu, "position", 3)
        self.indices = gpu.types.GPUIndexBuf(type="TRIS", seq=indices)

    def update(self, gpu, graph):
        self.world = self.parts[0][0].evaluated_get(graph).matrix_world.copy()
        for obj, vertices, view, corners, npoly, nloop in self.parts:
            obj_eval = obj.evaluated_get(graph)
            mesh = obj_eval.data
            if (len(mesh.vertices), len(mesh.polygons), len(mesh.loops)) != (len(vertices), npoly, nloop):
                raise ValueError(_GEOMETRY)
            mesh.attributes["position"].data.foreach_get("vector", vertices.ravel())
            if obj_eval.matrix_world != self.world:
                # 一部の骨に追従する小物だけが移動した場合も、処理は現在の座標変換を反映します。
                offset = np.asarray(self.world.inverted_safe() @ obj_eval.matrix_world, np.float32)
                vertices[:] = vertices @ offset[:3, :3].T + offset[:3, 3]
            if corners is not None:
                np.take(vertices, corners, axis=0, out=view)
        vertex_buffer = gpu.types.GPUVertBuf(format=self.fmt, len=len(self.coords))
        vertex_buffer.attr_fill(id=0, data=self.coords)
        self.batch = gpu.types.GPUBatch(type="TRIS", buf=vertex_buffer, elem=self.indices)
        self.batch.vertbuf_add(self.colors)

    def draw(self, shader, projection, view):
        shader.bind()
        shader.uniform_float("projection", projection)
        shader.uniform_float("local_to_view", view @ self.world)
        if self.texture:
            shader.uniform_sampler("albedo", self.texture)
        self.batch.draw(shader)


def _surface(gpu, kind):
    interface = gpu.types.GPUStageInterfaceInfo("astra_vary")
    interface.smooth("VEC4", "vCol")
    interface.smooth("VEC3", "vPos")
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant("MAT4", "projection")
    info.push_constant("MAT4", "local_to_view")
    info.vertex_in(0, "VEC3", "position")
    info.vertex_in(1, "VEC4", "color_uv")
    info.vertex_out(interface)
    info.fragment_out(0, "VEC4", "fragColor")
    info.vertex_source("""
void main(){
    vCol = color_uv;
    vec4 p = local_to_view * vec4(position, 1.0);
    vPos = p.xyz;
    gl_Position = projection * p;
}
""")
    color = "vCol.rgb"
    tone = "pow(raw*1.15 / (raw+.34),vec3(.405))"
    if kind != "color":
        info.sampler(0, "FLOAT_2D", "albedo")
        color = "texture(albedo, vCol.xy).rgb"
        if kind == "nearest":
            # 処理は隣接画素を混ぜない画像の暗部を維持し、図柄の境目を保ちます。
            color = "texelFetch(albedo, ivec2(fract(vCol.xy)*vec2(textureSize(albedo,0))), 0).rgb"
            tone = "pow(1.12*raw / (raw+.18),vec3(.89))"
    info.fragment_source(
        """
void main(){
    vec3 n = normalize(cross(dFdx(vPos),dFdy(vPos)));
    float light = abs(dot(n, normalize(vec3(-.5,1.21,.78))));
    float edge = abs(n.z);
    vec3 raw = max(COLOR,vec3(0.0));
    vec3 result = pow(raw,vec3(.45454545))*(.86+.11*light);
    if (vCol.a < .5){
        result = TONE*(.74+.32*light) + vec3(.10)*pow(1.-edge,2.);
    }
    result = mix(result*.80,result,smoothstep(.09,.31,edge));
    fragColor = vec4(clamp(result*.96 + vec3(.018,.018,.026),0.,1.),1.);
}
""".replace("COLOR", color).replace("TONE", tone)
    )
    return gpu.shader.create_from_info(info)


def _background(gpu):
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, "VEC2", "corner")
    info.sampler(0, "FLOAT_2D", "inputbuf")
    info.push_constant("VEC4", "left")
    info.push_constant("VEC4", "right")
    for name in ("leftHeel", "leftBall", "rightHeel", "rightBall"):
        info.push_constant("VEC4", name)
    info.push_constant("VEC2", "resolution")
    info.fragment_out(0, "VEC4", "outColor")
    info.vertex_source("void main(){gl_Position=vec4(corner,0.,1.);}")
    # 描画処理は画面上の位置と床からの高さを使い、画素から足裏の線分までの距離を計算します。
    # 処理は靴の傾きと靴全体の高さを分け、跳躍時には接地点の移動より緩やかに濃さを変えます。
    info.fragment_source("""
float footShade(vec2 uv, vec4 p, vec4 heel, vec4 ball) {
    vec2 aspect=vec2(resolution.x/resolution.y,1.);
    vec2 d=(uv-p.xy)*aspect;
    float fog=exp(-dot(d*d,vec2(250.,1850.)));
    vec2 scale=aspect*vec2(43.,125.);
    float h=min(heel.z,ball.z);
    vec3 a=vec3((uv-heel.xy)*scale,(heel.z-h)/.026);
    vec3 b=vec3((heel.xy-ball.xy)*scale,(ball.z-heel.z)/.026);
    vec3 c=a+b*clamp(-dot(a,b)/max(dot(b,b),1e-8),0.,1.);
    float core=exp(-dot(c,c)-h*h/(.037*.037));
    return .20*core*p.w + .09*fog*p.z;
}
void main(){
    ivec2 base=2*ivec2(gl_FragCoord.xy);
    vec4 sum=texelFetch(inputbuf,base,0);
    sum+=texelFetch(inputbuf,base+ivec2(0,1),0);
    sum+=texelFetch(inputbuf,base+ivec2(1,0),0);
    sum+=texelFetch(inputbuf,base+ivec2(1,1),0);
    vec4 fg=sum*.25;
    vec2 uv=gl_FragCoord.xy/resolution;
    vec3 back=mix(vec3(.91,.926,.96),vec3(.685,.72,.775),smoothstep(.18,.46,uv.y));
    back*=1.-footShade(uv,left,leftHeel,leftBall)-footShade(uv,right,rightHeel,rightBall);
    outColor=vec4(fg.rgb+(1.-fg.a)*back,1.);
}
""")
    buf = gpu.types.GPUVertBuf(format=_format(gpu, "corner", 2), len=4)
    buf.attr_fill(id=0, data=np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], np.float32))
    return gpu.shader.create_from_info(info), gpu.types.GPUBatch(type="TRI_STRIP", buf=buf)


def _calibration(rig, profile, side):
    """処理は測定済みの足裏の点を、足とすねの基準姿勢から見た座標に変換します。"""
    profiles = profile.get("sole_profile")
    if not isinstance(profiles, dict) or profile.get("controls"):
        return None
    cfg = profiles.get(side)
    if not isinstance(cfg, dict) or cfg.get("status") not in ("weighted", "rigid"):
        return None
    main = cfg.get("samples") if cfg["status"] == "weighted" else []
    extra = cfg.get("pivot_samples", [])
    if (
        not isinstance(main, list)
        or not isinstance(extra, list)
        or not 3 <= len(main) + len(extra) <= 2048
        or (cfg["status"] == "weighted" and len(main) < 3)
        or any(not isinstance(row, (tuple, list)) or len(row) != 4 for row in main + extra)
    ):
        return None
    h = profile["height"]
    try:
        rows = np.asarray(main + extra, dtype=float)
        if rows.shape != (len(main) + len(extra), 4) or not np.isfinite(rows).all():
            return None
        v = rows[:, 3:4]
        if np.any((v < 0) | (v > 1)) or np.max(np.abs(rows[:, :3])) > h:
            return None
        if not np.ptp(rows[:, :2], axis=0).any():
            return None
        if cfg["status"] == "rigid" and np.max(v) >= 0.005:
            return None
        names = [profile["roles"][side + suffix] for suffix in ("_foot", "_shin")]
        ankle = profile["bones"][names[0]]["head"]
        points = np.column_stack((rows[:, :3] + np.asarray(ankle), np.ones(len(rows))))
        local = []
        for bone, weight in zip(names, (1.0 - v, v)):
            rest = np.asarray(rig.matrix_world @ rig.data.bones[bone].matrix_local, dtype=float)
            local.append((bone, (points @ np.linalg.inv(rest).T) * weight))
    except (KeyError, TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
        # 処理は計測値を読めない場合も、動作に記録された両端の位置で簡易表示を続けます。
        return None
    # 処理は足裏の前後に向けて仮の傾斜をつけ、床の近くにある両端を見つけます。
    tilt = rows[:, :3] @ np.asarray(profile["front"]) * (0.125 / h)
    return local, np.stack([tilt, -tilt])


def _surface_points(rig, profile, calibration):
    local, slope = calibration
    cloud = sum(
        offset @ np.asarray(rig.matrix_world @ rig.pose.bones[bone].matrix)[:3].T for bone, offset in local
    )
    z = cloud[:, 2]
    cost = (z - z.min()) / profile["height"] + slope
    # 処理は最低点が隣の頂点に変わっても影が飛ばないよう、近くの点の位置を連続的に平均します。
    weights = np.exp(-(cost - cost.min(axis=1, keepdims=True)) / 0.0025)
    centers = weights @ cloud / weights.sum(axis=1, keepdims=True)
    # 平均で最低位置が上がる分だけ、処理は影の両端を下げます。
    centers[:, 2] += z.min() - centers[:, 2].min()
    return centers


def _foot(motion, side, frame, transform, surface=None):
    """処理は足全体の薄い影の中心と、床に近い部分の影を計算する両端を画面へ投影します。"""
    rig = motion["rig"]
    front = np.asarray(rig["front"])
    basis = np.column_stack([np.cross([0.0, 0.0, 1.0], front), -front, [0.0, 0.0, 1.0]])
    pos = motion["positions"]
    heel = np.asarray(pos[side + "_heel"][frame - 1])
    ball = np.asarray(pos[side + "_ball"][frame - 1])
    mean = (heel + ball) * 0.5
    height = rig["height"]
    strength = float(np.clip(1.0 - mean[2] / (0.085 * height), 0.09, 1.0))
    origin = np.asarray(rig["origin"])
    world = np.array([mean, heel, ball]) @ basis.T + origin
    if surface is not None:
        world[1:] = surface
    elevation = np.maximum((world[1:, 2] - origin[2]) / height, 0)
    world[:, 2] = origin[2]
    clip = world @ transform[:, :3].T + transform[:, 3]
    if (clip[:, 3] <= 1e-8).any():
        return ((0.0, 0.0, 0.0, 0.0),) * 3
    uv = clip[:, :2] / clip[:, 3:] * 0.5 + 0.5
    return (
        (float(uv[0, 0]), float(uv[0, 1]), strength, 1.0),
        (float(uv[1, 0]), float(uv[1, 1]), float(elevation[0]), 0.0),
        (float(uv[2, 0]), float(uv[2, 1]), float(elevation[1]), 0.0),
    )


def _groups(gpu, objects, graph):
    buckets = defaultdict(list)
    for obj in objects:
        current = obj.evaluated_get(graph)
        if current.data.polygons:
            key = tuple(np.asarray(current.matrix_world).ravel()), _texture(current.data)
            buckets[key].append(obj)
    if not buckets:
        raise ValueError(
            "簡易描画は骨格に関連する可視メッシュを取得できません。担当者は対象の骨格と表示設定を確認してください。"
        )
    return [_Group(gpu, members, graph, texture) for (_, texture), members in buckets.items()]


def _render(gpu, bpy, rig, motion, scene, objects, todo, buffers):
    width, height = scene.render.resolution_x, scene.render.resolution_y
    scene.frame_set(todo[0][0])
    groups = _groups(gpu, objects, bpy.context.evaluated_depsgraph_get())
    shaders = {kind: _surface(gpu, kind) for kind in {g.kind for g in groups}}
    off = gpu.types.GPUOffScreen(width * 2, height * 2)
    buffers.callback(off.free)
    target = gpu.types.GPUOffScreen(width, height)
    buffers.callback(target.free)
    buffers.callback(gpu.state.depth_test_set, gpu.state.depth_test_get())
    buffers.callback(gpu.state.depth_mask_set, gpu.state.depth_mask_get())
    buffers.callback(gpu.state.blend_set, gpu.state.blend_get())
    post, quad = _background(gpu)
    profile = motion["rig"]
    samples = {s: _calibration(rig, profile, s) for s in "lr"}
    samples = {s: pair for s, pair in samples.items() if pair is not None}
    count = 0
    for frame, jobs in todo:
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        for group in groups:
            group.update(gpu, graph)
        surfaces = {}
        if samples:
            evaluated = rig.evaluated_get(graph)
            surfaces = {s: _surface_points(evaluated, profile, pair) for s, pair in samples.items()}
        for camera, path in jobs:
            camera = camera.evaluated_get(graph)
            if camera.data.type not in {"PERSP", "ORTHO"}:
                raise ValueError(
                    "簡易描画には透視投影か平行投影のカメラが必要です。担当者は front を指定してください。"
                )
            proj = camera.calc_matrix_camera(graph, x=width, y=height)
            view = camera.matrix_world.normalized().inverted_safe()
            transform = np.asarray(proj @ view)
            with off.bind():
                gpu.state.depth_mask_set(True)
                gpu.state.depth_test_set("LESS_EQUAL")
                gpu.state.face_culling_set("NONE")
                gpu.state.blend_set("NONE")
                gpu.state.active_framebuffer_get().clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
                for group in groups:
                    group.draw(shaders[group.kind], proj, view)
            with target.bind():
                gpu.state.depth_test_set("NONE")
                gpu.state.depth_mask_set(False)
                post.bind()
                post.uniform_sampler("inputbuf", off.texture_color)
                for prefix, side in (("left", "l"), ("right", "r")):
                    soft, heel, ball = _foot(motion, side, frame, transform, surfaces.get(side))
                    post.uniform_float(prefix, soft)
                    post.uniform_float(prefix + "Heel", heel)
                    post.uniform_float(prefix + "Ball", ball)
                post.uniform_float("resolution", (float(width), float(height)))
                quad.draw(post)
                buf = gpu.state.active_framebuffer_get().read_color(0, 0, width, height, 4, 0, "UBYTE")
                gpu.shader.unbind()
                pixels = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 4)
                count += _save(path, pixels)
    return count


def preview(rig, motion, scene, cameras, opts):
    """処理は指定したフレームを各カメラから描き、新たに保存した画像の枚数を返します。"""
    _warn(opts, _SUMMARY)
    _warn(opts, _COLORS)
    todo = list(_todo(cameras, opts))
    if not todo:
        return 0
    import bpy

    if not bpy.app.background:
        raise ValueError("担当者は簡易描画を Blender のバックグラウンド処理で実行してください。")
    try:
        import gpu

        gpu.init()
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise ValueError(_NO_GPU) from exc
    if (
        max(scene.render.resolution_x, scene.render.resolution_y) * 2
        > gpu.capabilities.max_texture_size_get()
    ):
        raise ValueError("描画用画像が GPU の上限を超えます。担当者は出力解像度を下げてください。")
    objects = [obj for obj in scene.objects if _subject(obj, rig)]
    with ExitStack() as restore:
        restore.callback(scene.frame_set, scene.frame_current, subframe=scene.frame_subframe)
        for obj in objects:
            for modifier in obj.modifiers:
                if modifier.type in {"SUBSURF", "SOLIDIFY"} and modifier.show_viewport:
                    restore.callback(setattr, modifier, "show_viewport", True)
                    modifier.show_viewport = False
        try:
            return _render(gpu, bpy, rig, motion, scene, objects, todo, restore)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Blender は簡易描画を完了できませんでした。担当者は --engine eevee で再実行してください。詳細は「{exc}」です。"
            ) from exc
