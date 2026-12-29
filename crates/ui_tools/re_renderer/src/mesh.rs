use re_span::Span;

use ecolor::Rgba;
use smallvec::{SmallVec, smallvec};

use crate::allocator::create_and_fill_uniform_buffer_batch;
use crate::label::Label;
use crate::renderer::MeshRenderer;
use crate::resource_managers::GpuTexture2D;
use crate::wgpu_resources::{BindGroupDesc, BindGroupEntry, BufferDesc, GpuBindGroup, GpuBuffer};
use crate::{RenderContext, Rgba32Unmul};

/// Defines how mesh vertices are built.
pub mod mesh_vertices {
    use crate::wgpu_resources::VertexBufferLayout;

    /// Vertex buffer layouts describing how vertex data should be laid out.
    ///
    /// Needs to be kept in sync with `mesh_vertex.wgsl`.
    pub fn vertex_buffer_layouts() -> smallvec::SmallVec<[VertexBufferLayout; 4]> {
        // TODO(andreas): Compress normals. Afaik Octahedral Mapping is the best by far, see https://jcgt.org/published/0003/02/01/
        VertexBufferLayout::from_formats(
            [
                wgpu::VertexFormat::Float32x3, // position
                wgpu::VertexFormat::Unorm8x4,  // RGBA
                wgpu::VertexFormat::Float32x3, // normal
                wgpu::VertexFormat::Float32x2, // texcoord
            ]
            .into_iter(),
        )
    }

    /// Next vertex attribute index that can be used for another vertex buffer.
    pub fn next_free_shader_location() -> u32 {
        vertex_buffer_layouts()
            .iter()
            .flat_map(|layout| layout.attributes.iter())
            .max_by(|a1, a2| a1.shader_location.cmp(&a2.shader_location))
            .unwrap()
            .shader_location
            + 1
    }
}

#[derive(Clone)]
pub struct CpuMesh {
    pub label: Label,

    /// Non-empty array of vertex triangle indices.
    ///
    /// The length has to be a multiple of 3.
    pub triangle_indices: Vec<glam::UVec3>,

    /// Non-empty array of vertex positions.
    pub vertex_positions: Vec<glam::Vec3>,

    /// Per-vertex albedo color.
    /// Must be equal in length to [`Self::vertex_positions`].
    pub vertex_colors: Vec<Rgba32Unmul>,

    /// Must be equal in length to [`Self::vertex_positions`].
    /// Use ZERO for unshaded.
    pub vertex_normals: Vec<glam::Vec3>,

    /// Must be equal in length to [`Self::vertex_positions`].
    pub vertex_texcoords: Vec<glam::Vec2>,

    pub materials: SmallVec<[Material; 1]>,

    /// Object space bounding box.
    pub bbox: re_math::BoundingBox,
}

impl CpuMesh {
    /// Replaces the normals with flat per-triangle face normals.
    ///
    /// If there are exactly three vertices per triangle and every vertex is referenced at most
    /// once across valid triangles, the normals are written in place.
    /// Otherwise vertices are un-shared so each triangle gets its own three, which keeps
    /// [`Material::index_range`] valid.
    ///
    /// Triangles with out-of-bounds indices are collapsed to a degenerate triangle.
    /// Does nothing if the colors or texcoords don't match the positions in length.
    pub fn compute_flat_normals(&mut self) {
        self.compute_flat_normals_except(&[]);
    }

    /// Like [`Self::compute_flat_normals`], but keeps the existing normals of the vertices in
    /// `ranges_to_keep`, which must be sorted and non-overlapping.
    pub fn compute_flat_normals_except(&mut self, ranges_to_keep: &[std::ops::Range<usize>]) {
        re_tracing::profile_function!();

        let num_vertices = self.vertex_positions.len();
        if self.vertex_colors.len() != num_vertices || self.vertex_texcoords.len() != num_vertices {
            return;
        }
        re_log::debug_assert!(
            ranges_to_keep.windows(2).all(|w| w[0].end <= w[1].start),
            "ranges_to_keep must be sorted and non-overlapping"
        );
        let keep = |i: usize| {
            if ranges_to_keep.is_empty() {
                return false;
            }
            let next = ranges_to_keep.partition_point(|range| range.end <= i);
            ranges_to_keep
                .get(next)
                .is_some_and(|range| range.start <= i)
        };
        let face_normal = |[a, b, c]: [glam::Vec3; 3]| (b - a).cross(c - a).normalize_or_zero();

        if self.has_unshared_vertices() {
            self.vertex_normals.resize(num_vertices, glam::Vec3::ZERO);
            for triangle in &mut self.triangle_indices {
                let corners = triangle.to_array().map(|i| i as usize);
                if corners.iter().any(|&i| num_vertices <= i) {
                    *triangle = glam::UVec3::ZERO;
                    continue;
                }
                let normal = face_normal(corners.map(|i| self.vertex_positions[i]));
                for i in corners {
                    if !keep(i) {
                        self.vertex_normals[i] = normal;
                    }
                }
            }
            return;
        }

        let num_corners = self.triangle_indices.len() * 3;
        let mut positions = Vec::with_capacity(num_corners);
        let mut colors = Vec::with_capacity(num_corners);
        let mut normals = Vec::with_capacity(num_corners);
        let mut texcoords = Vec::with_capacity(num_corners);

        for triangle in &mut self.triangle_indices {
            let corners = triangle.to_array().map(|i| i as usize);
            if corners.iter().any(|&i| num_vertices <= i) {
                *triangle = glam::UVec3::ZERO;
                continue;
            }
            let normal = face_normal(corners.map(|i| self.vertex_positions[i]));

            let first = positions.len() as u32;
            for i in corners {
                positions.push(self.vertex_positions[i]);
                colors.push(self.vertex_colors[i]);
                normals.push(if keep(i) {
                    self.vertex_normals.get(i).copied().unwrap_or(normal)
                } else {
                    normal
                });
                texcoords.push(self.vertex_texcoords[i]);
            }
            *triangle = glam::uvec3(first, first + 1, first + 2);
        }

        self.vertex_positions = positions;
        self.vertex_colors = colors;
        self.vertex_normals = normals;
        self.vertex_texcoords = texcoords;
    }

    /// Returns `true` if there are exactly three vertices per triangle and no vertex is referenced
    /// more than once across valid triangles.
    fn has_unshared_vertices(&self) -> bool {
        let num_vertices = self.vertex_positions.len();
        if self.triangle_indices.len().checked_mul(3) != Some(num_vertices) {
            return false;
        }

        // Fast path for sequential indices `0, 1, 2, 3, …` without allocating a bitset.
        if self
            .triangle_indices
            .iter()
            .enumerate()
            .all(|(tri_idx, tri)| {
                let base = tri_idx * 3;
                tri.x as usize == base && tri.y as usize == base + 1 && tri.z as usize == base + 2
            })
        {
            return true;
        }

        let mut seen = vec![0u64; num_vertices.div_ceil(64)];
        for triangle in &self.triangle_indices {
            let corners = triangle.to_array().map(|i| i as usize);
            if corners.iter().any(|&i| num_vertices <= i) {
                continue;
            }
            for i in corners {
                let word = &mut seen[i / 64];
                let bit = 1u64 << (i % 64);
                if (*word & bit) != 0 {
                    return false;
                }
                *word |= bit;
            }
        }

        true
    }

    #[track_caller]
    pub fn sanity_check(&self) -> Result<(), MeshError> {
        re_tracing::profile_function!();

        let Self {
            label: _,
            triangle_indices,
            vertex_positions,
            vertex_colors,
            vertex_normals,
            vertex_texcoords,
            materials: _,
            bbox,
        } = self;

        let num_pos = vertex_positions.len();
        let num_color = vertex_colors.len();
        let num_normals = vertex_normals.len();
        let num_texcoords = vertex_texcoords.len();

        if num_pos != num_color {
            return Err(MeshError::WrongNumberOfColors { num_pos, num_color });
        }
        if num_pos != num_normals {
            return Err(MeshError::WrongNumberOfNormals {
                num_pos,
                num_normals,
            });
        }
        if num_pos != num_texcoords {
            return Err(MeshError::WrongNumberOfTexcoord {
                num_pos,
                num_texcoords,
            });
        }
        if self.vertex_positions.is_empty() {
            return Err(MeshError::ZeroVertices);
        }

        if self.triangle_indices.is_empty() {
            return Err(MeshError::ZeroIndices);
        }

        if bbox.is_nan() || !bbox.is_finite() || bbox.is_nothing() {
            return Err(MeshError::InvalidBbox(*bbox));
        }

        for indices in triangle_indices {
            let max_index = indices.max_element();
            if num_pos <= max_index as usize {
                return Err(MeshError::IndexOutOfBounds {
                    num_pos,
                    index: max_index,
                });
            }
        }

        Ok(())
    }
}

#[derive(thiserror::Error, Debug)]
pub enum MeshError {
    #[error(
        "Number of vertex positions {num_pos} differed from the number of vertex colors {num_color}"
    )]
    WrongNumberOfColors { num_pos: usize, num_color: usize },

    #[error(
        "Number of vertex positions {num_pos} differed from the number of vertex normals {num_normals}"
    )]
    WrongNumberOfNormals { num_pos: usize, num_normals: usize },

    #[error(
        "Number of vertex positions {num_pos} differed from the number of vertex tex-coords {num_texcoords}"
    )]
    WrongNumberOfTexcoord {
        num_pos: usize,
        num_texcoords: usize,
    },

    #[error("Mesh has no vertices.")]
    ZeroVertices,

    #[error("Mesh has no triangle indices.")]
    ZeroIndices,

    #[error("Mesh has an invalid bounding box {0:?}")]
    InvalidBbox(re_math::BoundingBox),

    #[error("Index {index} was out of bounds for {num_pos} vertex positions")]
    IndexOutOfBounds { num_pos: usize, index: u32 },

    #[error(transparent)]
    CpuWriteGpuReadError(#[from] crate::allocator::CpuWriteGpuReadError),

    #[error(transparent)]
    Renderer(#[from] crate::RendererRegistrationError),
}

const _: () = assert!(
    std::mem::size_of::<MeshError>() <= 64,
    "Error type is too large. Try to reduce its size by boxing some of its variants.",
);

#[derive(Clone)]
pub struct Material {
    pub label: Label,

    /// Index range within the owning [`CpuMesh`] that should be rendered with this material.
    pub index_range: Span<u32>,

    /// Base color texture, also known as albedo.
    /// (not optional, needs to be at least a 1pix texture with a color!)
    pub albedo: GpuTexture2D,

    /// Factor applied to the decoded albedo color.
    pub albedo_factor: Rgba,
}

#[derive(Clone)]
pub struct GpuMesh {
    // It would be desirable to put both vertex and index buffer into the same buffer, BUT
    // WebGL doesn't allow us to do so! (see https://github.com/gfx-rs/wgpu/pull/3157)
    pub index_buffer: GpuBuffer,

    /// Buffer for all vertex data, subdivided in several sections for different vertex buffer bindings.
    /// See [`mesh_vertices`]
    pub vertex_buffer_combined: GpuBuffer,
    pub vertex_buffer_positions_range: Span<u64>,
    pub vertex_buffer_colors_range: Span<u64>,
    pub vertex_buffer_normals_range: Span<u64>,
    pub vertex_buffer_texcoord_range: Span<u64>,

    pub index_buffer_range: Span<u64>,

    /// Every mesh has at least one material.
    pub materials: SmallVec<[GpuMaterial; 1]>,

    /// Object space bounding box.
    ///
    /// Needed for distance sorting.
    pub bbox: re_math::BoundingBox,
}

impl GpuMesh {
    /// Returns the byte size this `GpuMesh` uses in total.
    pub fn gpu_byte_size(&self) -> u64 {
        self.index_buffer.inner.size() + self.vertex_buffer_combined.size()
    }
}

#[derive(Clone)]
pub struct GpuMaterial {
    /// Index range within the owning [`CpuMesh`] that should be rendered with this material.
    pub index_range: Span<u32>,

    pub bind_group: GpuBindGroup,

    /// Whether there's any transparency in this material.
    pub has_transparency: bool,
}

pub(crate) mod gpu_data {
    use crate::wgpu_buffer_types;

    /// Internally supported texture formats for our textures.
    ///
    /// Keep in sync with the `FORMAT_` constants in `instanced_mesh.wgsl`
    #[repr(u32)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum TextureFormat {
        Rgba = 0,
        Grayscale = 1,
    }

    /// Keep in sync with [`MaterialUniformBuffer`] in `instanced_mesh.wgsl`
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct MaterialUniformBuffer {
        albedo_factor: ecolor::Rgba,
        texture_format: wgpu_buffer_types::U32RowPadded,
        end_padding: [wgpu_buffer_types::PaddingRow; 16 - 2],
    }

    impl MaterialUniformBuffer {
        pub fn new(albedo_factor: ecolor::Rgba, texture_format: TextureFormat) -> Self {
            Self {
                albedo_factor,
                texture_format: (texture_format as u32).into(),
                end_padding: Default::default(),
            }
        }
    }
}

impl GpuMesh {
    // TODO(andreas): Take read-only context here and make uploads happen on staging belt.
    pub fn new(ctx: &RenderContext, data: &CpuMesh) -> Result<Self, MeshError> {
        re_tracing::profile_function!();

        data.sanity_check()?;

        re_log::trace!(
            "uploading new mesh named {:?} with {} vertices and {} triangles",
            data.label.get(),
            data.vertex_positions.len(),
            data.triangle_indices.len(),
        );

        // TODO(andreas): Have a variant that gets this from a stack allocator.
        let vb_positions_size = (data.vertex_positions.len() * size_of::<glam::Vec3>()) as u64;
        let vb_color_size = (data.vertex_colors.len() * size_of::<Rgba32Unmul>()) as u64;
        let vb_normals_size = (data.vertex_normals.len() * size_of::<glam::Vec3>()) as u64;
        let vb_texcoords_size = (data.vertex_texcoords.len() * size_of::<glam::Vec2>()) as u64;

        let vb_combined_size =
            vb_positions_size + vb_color_size + vb_normals_size + vb_texcoords_size;

        let pools = &ctx.gpu_resources;
        let device = &ctx.device;

        let vertex_buffer_combined = {
            let vertex_buffer_combined = pools.buffers.alloc(
                device,
                &BufferDesc {
                    label: format!("{} - vertices", data.label).into(),
                    size: vb_combined_size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            );

            let mut staging_buffer = ctx.cpu_write_gpu_read_belt.lock().allocate::<u8>(
                &ctx.device,
                &ctx.gpu_resources.buffers,
                vb_combined_size as _,
            )?;
            staging_buffer.extend_from_slice(bytemuck::cast_slice(&data.vertex_positions))?;
            staging_buffer.extend_from_slice(bytemuck::cast_slice(&data.vertex_colors))?;
            staging_buffer.extend_from_slice(bytemuck::cast_slice(&data.vertex_normals))?;
            staging_buffer.extend_from_slice(bytemuck::cast_slice(&data.vertex_texcoords))?;
            staging_buffer.copy_to_buffer(
                ctx.active_frame.before_view_builder_encoder.lock().get(),
                &vertex_buffer_combined,
                0,
            )?;
            vertex_buffer_combined
        };

        let index_buffer_size = (size_of::<glam::UVec3>() * data.triangle_indices.len()) as u64;
        let index_buffer = {
            let index_buffer = pools.buffers.alloc(
                device,
                &BufferDesc {
                    label: format!("{} - indices", data.label).into(),
                    size: index_buffer_size,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            );

            let mut staging_buffer = ctx.cpu_write_gpu_read_belt.lock().allocate::<glam::UVec3>(
                &ctx.device,
                &ctx.gpu_resources.buffers,
                data.triangle_indices.len(),
            )?;
            staging_buffer.extend_from_slice(bytemuck::cast_slice(&data.triangle_indices))?;
            staging_buffer.copy_to_buffer(
                ctx.active_frame.before_view_builder_encoder.lock().get(),
                &index_buffer,
                0,
            )?;
            index_buffer
        };

        let materials = {
            let uniform_buffer_bindings = create_and_fill_uniform_buffer_batch(
                ctx,
                format!("{} - material uniforms", data.label).into(),
                data.materials.iter().map(|material| {
                    gpu_data::MaterialUniformBuffer::new(
                        material.albedo_factor,
                        if material.albedo.texture.format().components() == 1 {
                            gpu_data::TextureFormat::Grayscale
                        } else {
                            gpu_data::TextureFormat::Rgba
                        },
                    )
                }),
            );

            let mut materials = SmallVec::with_capacity(data.materials.len());

            // The bind group layout must be in sync with the mesh renderer.
            let mesh_bind_group_layout = ctx.renderer::<MeshRenderer>()?.bind_group_layout;

            for (material, uniform_buffer_binding) in
                std::iter::zip(&data.materials, uniform_buffer_bindings)
            {
                let bind_group = pools.bind_groups.alloc(
                    device,
                    pools,
                    &BindGroupDesc {
                        label: material.label.clone(),
                        entries: smallvec![
                            BindGroupEntry::DefaultTextureView(material.albedo.handle()),
                            uniform_buffer_binding
                        ],
                        layout: mesh_bind_group_layout,
                    },
                );

                // TODO(#12223): handle texture transparency
                let is_transparent = material.albedo_factor.a() < 1.0;

                materials.push(GpuMaterial {
                    index_range: material.index_range,
                    bind_group,
                    has_transparency: is_transparent,
                });
            }
            materials
        };

        let vb_colors_start = vb_positions_size;
        let vb_normals_start = vb_colors_start + vb_color_size;
        let vb_texcoord_start = vb_normals_start + vb_normals_size;

        Ok(Self {
            index_buffer,
            vertex_buffer_combined,
            vertex_buffer_positions_range: Span::from_start_end(0, vb_positions_size),
            vertex_buffer_colors_range: Span::from_start_end(vb_colors_start, vb_normals_start),
            vertex_buffer_normals_range: Span::from_start_end(vb_normals_start, vb_texcoord_start),
            vertex_buffer_texcoord_range: Span::from_start_end(vb_texcoord_start, vb_combined_size),
            index_buffer_range: Span::from_start_end(0, index_buffer_size),
            materials,
            bbox: data.bbox,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_mesh(vertex_positions: Vec<glam::Vec3>, triangle_indices: Vec<glam::UVec3>) -> CpuMesh {
        let num_vertices = vertex_positions.len();
        CpuMesh {
            label: "test".into(),
            triangle_indices,
            vertex_colors: vec![Rgba32Unmul::WHITE; num_vertices],
            vertex_normals: Vec::new(),
            vertex_texcoords: vec![glam::Vec2::ZERO; num_vertices],
            bbox: crate::util::bounding_box_from_points(vertex_positions.iter().copied()),
            vertex_positions,
            materials: SmallVec::new(),
        }
    }

    #[test]
    fn compute_flat_normals_in_place_for_unshared_vertices() {
        let mut mesh = test_mesh(
            vec![
                glam::vec3(0.0, 0.0, 0.0),
                glam::vec3(1.0, 0.0, 0.0),
                glam::vec3(0.0, 1.0, 0.0),
                glam::vec3(0.0, 0.0, 0.0),
                glam::vec3(0.0, 0.0, 1.0),
                glam::vec3(1.0, 0.0, 0.0),
            ],
            vec![glam::uvec3(0, 1, 2), glam::uvec3(3, 4, 5)],
        );
        let positions_ptr = mesh.vertex_positions.as_ptr();
        let indices_ptr = mesh.triangle_indices.as_ptr();

        mesh.compute_flat_normals();

        assert_eq!(mesh.vertex_positions.as_ptr(), positions_ptr);
        assert_eq!(mesh.triangle_indices.as_ptr(), indices_ptr);
        assert_eq!(
            mesh.vertex_normals,
            [[glam::Vec3::Z; 3], [glam::Vec3::Y; 3]].concat()
        );
    }

    #[test]
    fn compute_flat_normals_unshares_vertices() {
        let mut mesh = test_mesh(
            vec![
                glam::vec3(0.0, 0.0, 0.0),
                glam::vec3(1.0, 0.0, 0.0),
                glam::vec3(0.0, 1.0, 0.0),
                glam::vec3(0.0, 0.0, 1.0),
            ],
            vec![
                glam::uvec3(0, 1, 2),
                glam::uvec3(0, 3, 1),
                glam::uvec3(0, 1, 4),
            ],
        );

        mesh.compute_flat_normals();
        mesh.sanity_check().unwrap();

        assert_eq!(
            mesh.triangle_indices,
            vec![
                glam::uvec3(0, 1, 2),
                glam::uvec3(3, 4, 5),
                glam::UVec3::ZERO
            ]
        );
        assert_eq!(
            mesh.vertex_normals,
            [[glam::Vec3::Z; 3], [glam::Vec3::Y; 3]].concat()
        );
    }

    #[test]
    fn compute_flat_normals_except_keeps_ranges() {
        let mut mesh = test_mesh(
            vec![
                glam::vec3(0.0, 0.0, 0.0),
                glam::vec3(1.0, 0.0, 0.0),
                glam::vec3(0.0, 1.0, 0.0),
                glam::vec3(0.0, 0.0, 1.0),
            ],
            vec![glam::uvec3(0, 1, 2), glam::uvec3(0, 3, 1)],
        );
        mesh.vertex_normals = vec![glam::Vec3::X; 4];

        mesh.compute_flat_normals_except(std::slice::from_ref(&(0..3)));

        assert_eq!(
            mesh.vertex_normals,
            vec![
                glam::Vec3::X,
                glam::Vec3::X,
                glam::Vec3::X,
                glam::Vec3::X,
                glam::Vec3::Y,
                glam::Vec3::X,
            ]
        );
    }

    #[test]
    fn compute_flat_normals_unshares_shared_vertices_when_three_per_triangle() {
        let unused = glam::Vec3::splat(10.0);

        // Two triangles sharing vertices `0` and `1`, plus two unused vertices so `3 * T == V`.
        let mut mesh = test_mesh(
            vec![
                glam::Vec3::ZERO,
                glam::Vec3::X,
                glam::Vec3::Y,
                glam::Vec3::Z,
                unused,
                unused,
            ],
            vec![glam::uvec3(0, 1, 2), glam::uvec3(0, 3, 1)],
        );

        mesh.compute_flat_normals();
        mesh.sanity_check().unwrap();

        assert_eq!(
            mesh.triangle_indices,
            vec![glam::uvec3(0, 1, 2), glam::uvec3(3, 4, 5)]
        );
        assert_eq!(
            mesh.vertex_normals,
            [[glam::Vec3::Z; 3], [glam::Vec3::Y; 3]].concat()
        );

        // Sharing any single corner (`x`, `y`, or `z`) while the other two match sequential order,
        // or sharing via a degenerate triangle, must also un-share instead of writing in place.
        let tri0 = [glam::Vec3::ZERO, glam::Vec3::X, glam::Vec3::Y];
        for (second_tri, extra, expected_second_normal) in [
            (
                glam::uvec3(0, 4, 5),
                [unused, glam::Vec3::Z, glam::Vec3::X],
                glam::Vec3::Y,
            ),
            (
                glam::uvec3(3, 1, 5),
                [glam::Vec3::ZERO, unused, glam::Vec3::Z],
                glam::Vec3::NEG_Y,
            ),
            (
                glam::uvec3(3, 4, 2),
                [glam::Vec3::ZERO, glam::Vec3::Z, unused],
                glam::Vec3::NEG_X,
            ),
            (
                glam::UVec3::ZERO,
                [unused, unused, unused],
                glam::Vec3::ZERO,
            ),
        ] {
            let mut single_shared = test_mesh(
                [tri0, extra].concat(),
                vec![glam::uvec3(0, 1, 2), second_tri],
            );

            single_shared.compute_flat_normals();
            single_shared.sanity_check().unwrap();

            assert_eq!(
                single_shared.triangle_indices,
                vec![glam::uvec3(0, 1, 2), glam::uvec3(3, 4, 5)],
                "failed to un-share for second triangle {second_tri:?}"
            );
            assert_eq!(
                single_shared.vertex_normals,
                [[glam::Vec3::Z; 3], [expected_second_normal; 3]].concat(),
                "wrong normals for second triangle {second_tri:?}"
            );
        }
    }

    #[test]
    fn compute_flat_normals_in_place_for_non_sequential_unshared_vertices() {
        // Reversed triangles spanning past 64 vertices (across two bitset words) with no shared
        // vertices should still update normals in place without reallocating buffers.
        let num_tris = 22usize;
        let mut positions = Vec::with_capacity(num_tris * 3);
        let mut indices = Vec::with_capacity(num_tris);
        for t in 0..num_tris {
            if t % 2 == 0 {
                positions.extend_from_slice(&[glam::Vec3::ZERO, glam::Vec3::X, glam::Vec3::Y]);
            } else {
                positions.extend_from_slice(&[glam::Vec3::ZERO, glam::Vec3::Z, glam::Vec3::X]);
            }
            let base = (t * 3) as u32;
            indices.push(glam::uvec3(base, base + 1, base + 2));
        }
        indices.reverse();

        let mut mesh = test_mesh(positions.clone(), indices.clone());
        let positions_ptr = mesh.vertex_positions.as_ptr();
        let indices_ptr = mesh.triangle_indices.as_ptr();

        mesh.compute_flat_normals();
        mesh.sanity_check().unwrap();

        assert_eq!(mesh.vertex_positions.as_ptr(), positions_ptr);
        assert_eq!(mesh.triangle_indices.as_ptr(), indices_ptr);
        for t in 0..num_tris {
            let expected = if t % 2 == 0 {
                glam::Vec3::Z
            } else {
                glam::Vec3::Y
            };
            assert_eq!(&mesh.vertex_normals[t * 3..t * 3 + 3], &[expected; 3]);
        }

        // Sharing vertex 64 (in the second 64-bit bitset word) while vertex 0 is unshared must
        // un-share instead of writing in place (`3 * T == V == 66`, vertex 61 unused).
        positions[63] = glam::Vec3::ZERO;
        positions[64] = glam::Vec3::X;
        positions[65] = glam::Vec3::NEG_Z;
        indices[1] = glam::uvec3(60, 64, 62); // original triangle 20 in reversed order

        let mut shared_high = test_mesh(positions, indices);
        shared_high.compute_flat_normals();
        shared_high.sanity_check().unwrap();

        assert_eq!(&shared_high.vertex_normals[0..3], &[glam::Vec3::Y; 3]);
        assert_eq!(&shared_high.vertex_normals[3..6], &[glam::Vec3::Z; 3]);
    }

    #[test]
    fn compute_flat_normals_with_out_of_bounds_and_three_vertices_per_triangle() {
        let unused = glam::Vec3::splat(10.0);

        // Out-of-bounds triangle alongside unshared valid triangles stays in place without panic.
        let mut unshared = test_mesh(
            vec![
                glam::Vec3::ZERO,
                glam::Vec3::X,
                glam::Vec3::Y,
                unused,
                unused,
                unused,
            ],
            vec![glam::uvec3(0, 1, 2), glam::uvec3(3, 4, 99)],
        );
        let positions_ptr = unshared.vertex_positions.as_ptr();

        unshared.compute_flat_normals();
        unshared.sanity_check().unwrap();

        assert_eq!(unshared.vertex_positions.as_ptr(), positions_ptr);
        assert_eq!(
            unshared.triangle_indices,
            vec![glam::uvec3(0, 1, 2), glam::UVec3::ZERO]
        );
        assert_eq!(&unshared.vertex_normals[0..3], &[glam::Vec3::Z; 3]);

        // Out-of-bounds triangle alongside shared valid triangles (`3 * T == V == 9`) must still
        // un-share the valid triangles.
        let mut shared = test_mesh(
            vec![
                glam::Vec3::ZERO,
                glam::Vec3::X,
                glam::Vec3::Y,
                glam::Vec3::Z,
                unused,
                unused,
                unused,
                unused,
                unused,
            ],
            vec![
                glam::uvec3(0, 1, 2),
                glam::uvec3(0, 3, 1),
                glam::uvec3(4, 5, 99),
            ],
        );

        shared.compute_flat_normals();
        shared.sanity_check().unwrap();

        assert_eq!(
            shared.triangle_indices,
            vec![
                glam::uvec3(0, 1, 2),
                glam::uvec3(3, 4, 5),
                glam::UVec3::ZERO,
            ]
        );
        assert_eq!(
            shared.vertex_normals,
            [[glam::Vec3::Z; 3], [glam::Vec3::Y; 3]].concat()
        );
    }

    #[test]
    fn compute_flat_normals_except_unshares_when_three_per_triangle() {
        let unused = glam::Vec3::splat(10.0);

        // Vertex `0` is in `ranges_to_keep`, while vertex `1` is shared and not kept (`3 * T == V`).
        let mut mesh = test_mesh(
            vec![
                glam::Vec3::ZERO,
                glam::Vec3::X,
                glam::Vec3::Y,
                glam::Vec3::Z,
                unused,
                unused,
            ],
            vec![glam::uvec3(0, 1, 2), glam::uvec3(0, 3, 1)],
        );
        mesh.vertex_normals = vec![glam::Vec3::X; 6];

        mesh.compute_flat_normals_except(std::slice::from_ref(&(0..1)));
        mesh.sanity_check().unwrap();

        assert_eq!(
            mesh.vertex_normals,
            vec![
                glam::Vec3::X,
                glam::Vec3::Z,
                glam::Vec3::Z,
                glam::Vec3::X,
                glam::Vec3::Y,
                glam::Vec3::Y,
            ]
        );
    }
}
