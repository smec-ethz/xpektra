from xpektra.autodiff import chunked_grad
from xpektra.boundary import make_boundary_mesh, make_boundary_projection
from xpektra.green import BulkGreenOperator, SpectralView, SurfaceGreenOperator
from xpektra.preconditioner import (
    JacobiGreenPreconditioner,
    JacobiPreconditioner,
    LMPPreconditioner,
    SurfaceWoodburyPreconditioner,
    estimate_diagonal,
    make_generic_preconditioner,
    make_green_preconditioner,
    make_isotropic_preconditioner,
    make_jacobi_green_preconditioner,
    make_jacobi_preconditioner,
    make_lmp_preconditioner,
    make_surface_woodbury_preconditioner,
)
from xpektra.projection_operator import (
    GalerkinProjection,
    MoulinecSuquetProjection,
    ProjectionOperator,
)
from xpektra.scheme import (
    BackwardScheme,
    CentralScheme,
    ForwardScheme,
    FourierScheme,
    Hex1RScheme,
    HexFullScheme,
    Quad1RScheme,
    QuadFullScheme,
    StaggeredScheme,
    Tetra2Scheme,
)
from xpektra.solution_space import Field, SolutionSpace, State
from xpektra.space import SpectralSpace
from xpektra.spectral_operator import SpectralOperator
from xpektra.transform import (
    FFTTransform,
    PencilFFTTransform,
    RFFTTransform,
    SlabFFTTransform2D,
    SlabFFTTransform3D,
    SlabRFFTTransform2D,
    SlabRFFTTransform3D,
)

__all__ = [
    # helpers
    # scheme
    "BackwardScheme",
    "BulkGreenOperator",
    "CentralScheme",
    # transform
    "FFTTransform",
    # solution_space
    "Field",
    "ForwardScheme",
    "FourierScheme",
    # projection_operator
    "GalerkinProjection",
    "Hex1RScheme",
    "HexFullScheme",
    "JacobiGreenPreconditioner",
    "JacobiPreconditioner",
    "LMPPreconditioner",
    "MoulinecSuquetProjection",
    "PencilFFTTransform",
    "ProjectionOperator",
    "Quad1RScheme",
    "QuadFullScheme",
    "RFFTTransform",
    "SlabFFTTransform2D",
    "SlabFFTTransform3D",
    "SlabRFFTTransform2D",
    "SlabRFFTTransform3D",
    "SolutionSpace",
    "SpectralOperator",
    # space / operators
    "SpectralSpace",
    "SpectralView",
    "StaggeredScheme",
    "State",
    "SurfaceGreenOperator",
    "SurfaceWoodburyPreconditioner",
    "Tetra2Scheme",
    "chunked_grad",
    "estimate_diagonal",
    "make_boundary_mesh",
    "make_boundary_projection",
    "make_generic_preconditioner",
    "make_green_preconditioner",
    "make_isotropic_preconditioner",
    "make_jacobi_green_preconditioner",
    "make_jacobi_preconditioner",
    "make_lmp_preconditioner",
    "make_surface_woodbury_preconditioner",
]
