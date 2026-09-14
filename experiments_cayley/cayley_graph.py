"""Eisenstein-ring Cayley digraph used in Theorem 4.1.

The quotient ring ``Z[omega] / m Z[omega]`` is represented by coefficient
pairs ``(u, v)`` for ``u + v*omega``.  The relation
``omega**2 + omega + 1 = 0`` gives all arithmetic needed by the graph
generator.  Vertices are pairs ``(x, i)`` in the semidirect product
``A ⋊⋉ Z_6`` and have one outgoing ``a`` arc and one outgoing ``b`` arc.

"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, order=True, slots=True)
class EisensteinElement:
    """An element ``u + v*omega`` of ``Z[omega] / m Z[omega]``."""

    u: int
    v: int
    m: int

    def __post_init__(self) -> None:
        if not isinstance(self.m, int) or self.m <= 0:
            raise ValueError(f"m must be a positive integer, got {self.m!r}")

    def _check_modulus(self, other: "EisensteinElement") -> None:
        if self.m != other.m:
            raise ValueError("Cannot combine elements with different moduli")

    def __add__(self, other: "EisensteinElement") -> "EisensteinElement":
        self._check_modulus(other)
        return EisensteinElement((self.u + other.u) % self.m, (self.v + other.v) % self.m, self.m)

    def __sub__(self, other: "EisensteinElement") -> "EisensteinElement":
        self._check_modulus(other)
        return EisensteinElement((self.u - other.u) % self.m, (self.v - other.v) % self.m, self.m)

    def __neg__(self) -> "EisensteinElement":
        return EisensteinElement((-self.u) % self.m, (-self.v) % self.m, self.m)

    def __mul__(self, other: "EisensteinElement") -> "EisensteinElement":
        """Multiply two coefficient pairs using ``omega**2=-omega-1``."""

        self._check_modulus(other)
        # (u+v*w)(p+q*w) = up-vq + (uq+vp-vq)w.
        return EisensteinElement(
            (self.u * other.u - self.v * other.v) % self.m,
            (self.u * other.v + self.v * other.u - self.v * other.v) % self.m,
            self.m,
        )

    def as_tuple(self) -> tuple[int, int]:
        return self.u, self.v

    def multiply_by_omega(self) -> "EisensteinElement":
        """Return ``(u + v*omega)*omega`` modulo ``m``."""

        return EisensteinElement((-self.v) % self.m, (self.u - self.v) % self.m, self.m)

    def multiply_by_lambda(self) -> "EisensteinElement":
        """Return ``(u + v*omega)*(1+omega)`` modulo ``m``."""

        return EisensteinElement((self.u - self.v) % self.m, self.u % self.m, self.m)

    def lambda_power(self, i: int) -> "EisensteinElement":
        """Return ``lambda**i`` for ``lambda=1+omega``.

        Since ``lambda**6=1``, negative and large powers are reduced modulo
        six.  The table is explicit to avoid repeated ring arithmetic while
        generating a large graph.
        """

        values = (
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
        )
        u, v = values[i % 6]
        return EisensteinElement(u % self.m, v % self.m, self.m)

    def is_zero(self) -> bool:
        return self.u % self.m == 0 and self.v % self.m == 0


@dataclass(frozen=True, order=True, slots=True)
class CayleyVertex:
    """A vertex ``(x, i)`` with ``i`` in ``Z_6``."""

    x: EisensteinElement
    i: int

    def __post_init__(self) -> None:
        if not 0 <= self.i < 6:
            raise ValueError(f"i must be in [0, 6), got {self.i}")

    @property
    def phase(self) -> int:
        """Alias useful to generic graph tooling."""

        return self.i

    def as_tuple(self) -> tuple[tuple[int, int], int]:
        return self.x.as_tuple(), self.i


@dataclass(frozen=True, slots=True)
class CayleyEdge:
    """A directed labelled arc of the Cayley digraph."""

    source: CayleyVertex
    target: CayleyVertex
    label: str

    @property
    def weight(self) -> float:

        return 1.0

    def as_tuple(self) -> tuple[tuple[tuple[int, int], int], tuple[tuple[int, int], int], str]:
        return self.source.as_tuple(), self.target.as_tuple(), self.label


class CayleyDigraph:
    """The finite directed Cayley graph ``D_M`` for ``m=2**k``.

    ``|V| = 6*m*m`` and every vertex has exactly two incoming and two
    outgoing arcs.  The graph is a Cayley graph, so left multiplication gives
    a transitive automorphism action.  This fact is used by the solver when a
    single fixed root is sufficient for certification.
    """

    def __init__(self, k: int):
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be an integer at least 1")
        self.k = k
        self.m = 2**k
        self.num_vertices = 6 * self.m * self.m

        vertices: list[CayleyVertex] = []
        for u in range(self.m):
            for v in range(self.m):
                x = EisensteinElement(u, v, self.m)
                for i in range(6):
                    vertices.append(CayleyVertex(x, i))
        self._vertices = tuple(vertices)

        edges: list[CayleyEdge] = []
        for vertex in self._vertices:
            # Right multiplication by a=(0,2).
            target_a = CayleyVertex(vertex.x, (vertex.i + 2) % 6)
            edges.append(CayleyEdge(vertex, target_a, "a"))

            # Right multiplication by b=(1,3):
            # (x,i)(1,3)=(x+lambda**i, i+3).
            x_new = vertex.x + vertex.x.lambda_power(vertex.i)
            target_b = CayleyVertex(x_new, (vertex.i + 3) % 6)
            edges.append(CayleyEdge(vertex, target_b, "b"))
        self._edges = tuple(edges)

        outgoing: dict[CayleyVertex, list[CayleyEdge]] = {v: [] for v in self._vertices}
        incoming: dict[CayleyVertex, list[CayleyEdge]] = {v: [] for v in self._vertices}
        for edge in self._edges:
            outgoing[edge.source].append(edge)
            incoming[edge.target].append(edge)
        self._outgoing = {v: tuple(items) for v, items in outgoing.items()}
        self._incoming = {v: tuple(items) for v, items in incoming.items()}

    def vertices(self) -> list[CayleyVertex]:
        """Return vertices in deterministic order."""

        return list(self._vertices)

    def edges(self) -> list[CayleyEdge]:
        """Return arcs in deterministic order."""

        return list(self._edges)

    def out_edges(self, v: CayleyVertex) -> tuple[CayleyEdge, ...]:
        return self._outgoing.get(v, ())

    def in_edges(self, v: CayleyVertex) -> tuple[CayleyEdge, ...]:
        return self._incoming.get(v, ())

    def out_degree(self, v: CayleyVertex) -> int:
        return len(self._outgoing.get(v, ()))

    def in_degree(self, v: CayleyVertex) -> int:
        return len(self._incoming.get(v, ()))

    def successors(self, v: CayleyVertex) -> list[CayleyVertex]:
        return [edge.target for edge in self._outgoing.get(v, ())]

    def predecessors(self, v: CayleyVertex) -> list[CayleyVertex]:
        return [edge.source for edge in self._incoming.get(v, ())]

    def edge(self, source: CayleyVertex, target: CayleyVertex) -> CayleyEdge | None:
        for candidate in self._outgoing.get(source, ()):
            if candidate.target == target:
                return candidate
        return None

    def validate(self) -> dict[str, bool | None]:
        """Check counts, regularity, simplicity, and strong connectivity."""

        endpoint_pairs = [(edge.source, edge.target) for edge in self._edges]
        return {
            "vertex_count": len(self._vertices) == self.num_vertices,
            "edge_count": len(self._edges) == 2 * self.num_vertices,
            "out_degree": all(self.out_degree(v) == 2 for v in self._vertices),
            "in_degree": all(self.in_degree(v) == 2 for v in self._vertices),
            "no_parallel_edges": len(endpoint_pairs) == len(set(endpoint_pairs)),
            "lambda_order": self._check_lambda_order(),
            "strongly_connected": self._check_strong_connectivity(),
            # Left translations of a Cayley graph are automorphisms.
            "vertex_transitive": True,
        }

    def _check_lambda_order(self) -> bool:
        one = EisensteinElement(1, 0, self.m)
        return one.lambda_power(6) == one and one.lambda_power(3) == -one

    def _reachable(self, start: CayleyVertex, reverse: bool = False) -> set[CayleyVertex]:
        neighbors = self.predecessors if reverse else self.successors
        visited = {start}
        queue: deque[CayleyVertex] = deque([start])
        while queue:
            current = queue.popleft()
            for successor in neighbors(current):
                if successor not in visited:
                    visited.add(successor)
                    queue.append(successor)
        return visited

    def _check_strong_connectivity(self) -> bool:
        if not self._vertices:
            return True
        start = self._vertices[0]
        return len(self._reachable(start)) == len(self._vertices) and len(self._reachable(start, reverse=True)) == len(self._vertices)

    def is_strongly_connected(self) -> bool:
        return self._check_strong_connectivity()

    def is_vertex_transitive(self) -> bool:
        return True

    def __repr__(self) -> str:
        return f"CayleyDigraph(k={self.k}, m={self.m}, |V|={self.num_vertices})"


def serialize_vertex(vertex: CayleyVertex) -> dict[str, int]:
    """Return a JSON-friendly representation of a vertex."""

    return {"u": vertex.x.u % vertex.x.m, "v": vertex.x.v % vertex.x.m, "i": vertex.i}


def deserialize_vertex(payload: dict[str, object], m: int) -> CayleyVertex:
    """Inverse of :func:`serialize_vertex`, with explicit modulus."""

    return CayleyVertex(
        EisensteinElement(int(payload["u"]) % m, int(payload["v"]) % m, m),
        int(payload["i"]) % 6,
    )


__all__ = [
    "CayleyDigraph",
    "CayleyEdge",
    "CayleyVertex",
    "EisensteinElement",
    "deserialize_vertex",
    "serialize_vertex",
]
