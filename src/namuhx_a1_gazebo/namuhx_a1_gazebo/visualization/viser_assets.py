"""Convert the running Small House's Gazebo visuals to textured GLB assets."""

from functools import cache
from pathlib import Path
from urllib.parse import unquote

import collada
from gz.msgs10.empty_pb2 import Empty
from gz.msgs10.scene_pb2 import Scene
from gz.transport13 import Node
import numpy as np
from PIL import Image
import trimesh


def gazebo_scene(world):
    node = Node()
    success, scene = node.request(f'/world/{world}/scene/info', Empty(), Empty, Scene, 5000)
    if not success or not scene.model:
        raise RuntimeError(
            f'No scene from Gazebo world {world}. Check GZ_PARTITION and the running simulation.'
        )
    return scene


def pose_matrix(pose):
    q = pose.orientation
    matrix = trimesh.transformations.quaternion_matrix((q.w, q.x, q.y, q.z))
    p = pose.position
    matrix[:3, 3] = (p.x, p.y, p.z)
    return matrix


@cache
def load_texture(file):
    with Image.open(file) as source:
        image = source.convert('RGB')
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return image


def material_for(effect, file):
    options = {'roughnessFactor': 0.85, 'metallicFactor': 0.0, 'doubleSided': True}
    if effect is not None and isinstance(effect.diffuse, collada.material.Map):
        relative = effect.diffuse.sampler.surface.image.path
        options['baseColorTexture'] = load_texture((file.parent / relative).resolve())
    elif effect is not None and isinstance(effect.diffuse, (list, tuple)):
        options['baseColorFactor'] = tuple(np.clip(effect.diffuse, 0.0, 1.0))
    return trimesh.visual.material.PBRMaterial(**options)


def collada_meshes(file):
    source = collada.Collada(str(file))
    unit = source.assetInfo.unitmeter or 1.0
    if source.assetInfo.upaxis != 'Z_UP':
        raise ValueError(f'Expected Z-up visual mesh: {file}')
    for bound in source.scene.objects('geometry'):
        for primitive in bound.primitives():
            if not isinstance(primitive, collada.triangleset.BoundTriangleSet):
                primitive = primitive.triangleset()
            if primitive.vertex_index is None or not primitive.vertex_index.size:
                continue
            material = material_for(
                primitive.material.effect if primitive.material else None, file
            )
            indices = [primitive.vertex_index.ravel()]
            if primitive.normal_index is not None:
                normal_column = len(indices)
                indices.append(primitive.normal_index.ravel())
            if primitive.texcoordset:
                indices.append(primitive.texcoord_indexset[0].ravel())
            unique, faces = np.unique(np.column_stack(indices), axis=0, return_inverse=True)
            vertices = primitive.vertex[unique[:, 0]] * unit
            normals = (
                primitive.normal[unique[:, normal_column]]
                if primitive.normal_index is not None
                else None
            )
            texcoords = primitive.texcoordset[0][unique[:, -1]] if primitive.texcoordset else None
            yield trimesh.Trimesh(
                vertices=vertices,
                faces=faces.reshape(-1, 3),
                vertex_normals=normals,
                visual=trimesh.visual.TextureVisuals(uv=texcoords, material=material),
                process=False,
            )


@cache
def visual_meshes(file):
    if file.suffix.lower() == '.dae':
        return tuple(collada_meshes(file))
    return (trimesh.load_mesh(file),)


def visual_geometry(visual):
    geo = visual.geometry
    scale = np.eye(4)
    if geo.HasField('mesh'):
        filename = geo.mesh.filename
        file = Path(unquote(filename[7:]) if filename.startswith('file://') else filename)
        scale[np.arange(3), np.arange(3)] = (geo.mesh.scale.x, geo.mesh.scale.y, geo.mesh.scale.z)
        meshes = visual_meshes(file)
        if file.suffix.lower() == '.dae':
            return str(file), meshes, scale
        meshes = tuple(mesh.copy() for mesh in meshes)
    elif geo.HasField('cylinder'):
        meshes = (
            trimesh.creation.cylinder(
                radius=geo.cylinder.radius, height=geo.cylinder.length, sections=24
            ),
        )
    elif geo.HasField('sphere'):
        meshes = (trimesh.creation.icosphere(subdivisions=1, radius=geo.sphere.radius),)
    elif geo.HasField('box'):
        dims = geo.box.size
        meshes = (trimesh.creation.box((dims.x, dims.y, dims.z)),)
    else:
        raise ValueError(f'Unsupported geometry on {visual.name}')

    color = (0.20, 0.22, 0.24, 1.0)
    if visual.material.HasField('diffuse'):
        p = visual.material.diffuse
        color = (p.r, p.g, p.b, p.a)
    for mesh in meshes:
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=color,
            metallicFactor=0.0,
            roughnessFactor=0.8,
            alphaMode='BLEND' if color[3] < 0.98 else 'OPAQUE',
        )
        mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return f'{visual.name}:{visual.id}', meshes, scale


def add_model(output, model, parent):
    transform = parent @ pose_matrix(model.pose)
    for link in model.link:
        add_link(output, link, transform @ pose_matrix(link.pose))
    for child in model.model:
        add_model(output, child, transform)


def add_link(output, link, link_pose):
    for visual in link.visual:
        key, meshes, scale = visual_geometry(visual)
        placement = link_pose @ pose_matrix(visual.pose) @ scale
        for idx, mesh in enumerate(meshes):
            item = f'{key}:{idx}'
            output.geometry.setdefault(item, mesh)
            output.graph.update(frame_to=f'{visual.id}:{idx}', geometry=item, matrix=placement)


def export_scene(scene, output):
    output.mkdir(parents=True, exist_ok=True)
    house, exterior = trimesh.Scene(), trimesh.Scene()
    robot = None
    for model in scene.model:
        if model.name == 'a1':
            robot = model
        elif model.name == 'a1_lab_pedestrian':
            continue  # Live pose is drawn by WalkingFigure, never baked into the furniture.
        elif model.name.startswith(('HouseWall', 'RoomWindow')):
            add_model(exterior, model, np.eye(4))
        elif model.name != 'evaluation_camera':
            add_model(house, model, np.eye(4))
    if robot is None:
        raise RuntimeError('Gazebo scene has no A1 model')
    models = {'house': house, 'exterior': exterior}
    for link in robot.link:
        result = trimesh.Scene()
        add_link(result, link, np.eye(4))
        models[link.name] = result
    for name, result in models.items():
        if result.is_empty:
            raise RuntimeError(f'Gazebo scene is missing the {name} visuals')
        print(
            f'{name}: {len(result.graph.nodes_geometry)} visuals, bounds {result.bounds.tolist()}',
            flush=True,
        )
        path = output / f'{name}.glb'
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(
            result.export(file_type='glb', include_normals=True, extension_webp=True)
        )
        temporary.replace(path)
    # The live viewer only needs the exported GLBs after this conversion.
    visual_meshes.cache_clear()
    load_texture.cache_clear()
    return robot
