(* matrix.sig

   Dense real linear algebra over general m x n matrices, in pure Standard ML
   (Basis library only). This complements the fixed 2/3/4-dimensional vector
   and matrix types of a graphics library by handling arbitrary dimensions.

   Storage: a value of type `t` is a dense matrix stored as a flat
   `real array` in row-major order (entry (i, j) lives at index i * cols + j),
   together with its row and column counts. The type is opaque; build values
   with `fromRows`, `make`, `identity`, or `zeros`.

   Conventions:
   - Rows and columns are zero-indexed in `sub`/`update`.
   - All operations are pure unless noted; `update` mutates in place and is the
     only mutating operation (it returns unit).
   - Shape errors (e.g. adding mismatched matrices, multiplying with
     incompatible inner dimensions, decomposing a non-square matrix) raise
     `Dim` with a human-readable message.
   - `solve` and `inv` raise `Singular` when the matrix has no inverse (a zero
     pivot is encountered during elimination, within rounding error).
     Singularity is judged relative to the size of the matrix, so scaling a
     system up or down does not change the verdict. With u = dimension *
     machine epsilon, a pivot counts as zero when it is at most 100 * u times
     the largest entry of its column, each row first being divided by its own
     largest entry (`solve`, `inv`), 100 * u times its diagonal entry
     (`cholesky`), or u times its column's norm (`qr`, `lstsq`).
   - Real comparisons are the caller's concern; tests use an absolute
     tolerance. `eps` exposes the relative tolerance of the iterative routines
     (`svd`, `eigSym`) and of the rank cut-off (`rank`, `cond`, `pinv`). *)

signature MATRIX =
sig
  type t

  exception Dim of string
  exception Singular

  (* Relative tolerance for Jacobi convergence and numerical rank. *)
  val eps : real

  (* --- construction --- *)

  (* Build from a list of rows. All rows must have equal, non-zero length;
     otherwise raise Dim. An empty list raises Dim. *)
  val fromRows : real list list -> t
  (* make (r, c) x : an r x c matrix with every entry equal to x. r, c > 0. *)
  val make     : int * int -> real -> t
  (* zeros (r, c) : an r x c matrix of zeros. *)
  val zeros    : int * int -> t
  (* identity n : the n x n identity matrix. *)
  val identity : int -> t

  (* --- shape and elements --- *)

  val rows   : t -> int
  val cols   : t -> int
  (* sub (m, i, j) : entry at row i, column j (zero-indexed). Raises Dim if
     out of range. *)
  val sub    : t * int * int -> real
  (* update (m, i, j, x) : set entry (i, j) to x in place. Raises Dim if out
     of range. *)
  val update : t * int * int * real -> unit
  (* The rows of the matrix as a list of lists. *)
  val toRows : t -> real list list

  (* --- arithmetic --- *)

  (* Elementwise sum / difference; operands must share dimensions. *)
  val add       : t * t -> t
  val sub'      : t * t -> t
  val scale     : real -> t -> t
  (* Matrix product (a x b); cols a must equal rows b, else Dim. *)
  val mul       : t * t -> t
  val transpose : t -> t

  (* --- decompositions and solves --- *)

  (* LU decomposition with partial (row) pivoting of a square matrix A.
     Returns {l, u, p, sign} with:
       - l : unit lower-triangular (1s on the diagonal),
       - u : upper-triangular,
       - p : a permutation given as an int array where p[i] is the original
             row index now occupying row i, so that P*A = L*U,
       - sign : the determinant sign of P (+1.0 or ~1.0).
     Raises Dim if A is not square. A singular A still decomposes (U may have a
     zero on its diagonal); singularity is reported by `det`/`solve`/`inv`. *)
  val lu : t -> {l : t, u : t, p : int array, sign : real}

  (* Determinant via LU: sign * product of U's diagonal. Square only. *)
  val det : t -> real

  (* Solve A x = b for square A. b is given as a real list of length rows A;
     returns x as a real list. Raises Dim on shape mismatch, Singular if A is
     singular. *)
  val solve : t -> real list -> real list

  (* Inverse of a square matrix (via solving against the identity columns).
     Raises Singular if A is not invertible. *)
  val inv : t -> t

  (* QR decomposition (classical Gram-Schmidt with one reorthogonalisation
     pass for numerical stability) of an m x n matrix with m >= n and full
     column rank. Returns {q, r} where q is m x n with orthonormal columns, r
     is n x n upper-triangular, and q * r = A. Raises Dim if m < n, Singular
     if the columns are linearly dependent. *)
  val qr : t -> {q : t, r : t}

  (* --- scalar summaries and norms --- *)

  (* Sum of the diagonal of a square matrix. Raises Dim if not square. *)
  val trace : t -> real

  (* Maximum absolute column sum (the induced 1-norm). This and normInf are
     NaN if any entry is NaN. *)
  val norm1 : t -> real
  (* Maximum absolute row sum (the induced infinity-norm). *)
  val normInf : t -> real
  (* Frobenius norm: the square root of the sum of squared entries. *)
  val normFro : t -> real
  (* Spectral norm (the induced 2-norm) = the largest singular value. *)
  val norm2 : t -> real

  (* 2-norm condition number: the ratio of the largest to the smallest
     singular value. Real.posInf for a (numerically) rank-deficient matrix. *)
  val cond : t -> real

  (* --- further decompositions --- *)

  (* Cholesky factor of a symmetric positive-definite matrix: the lower-
     triangular L (with positive diagonal) such that A = L * Lᵀ. Raises Dim if
     A is not square, Singular if A is not (numerically) positive definite.
     Only the lower triangle of A is read. *)
  val cholesky : t -> t

  (* Singular value decomposition via one-sided Jacobi rotations. For an m x n
     matrix and k = min (m, n), returns {u, s, vt} where u is m x k with
     orthonormal columns (also when A is rank-deficient), s is a length-k array of singular values in
     descending order, and vt is the k x n matrix Vᵀ, so that
     A = u * diag(s) * vt. *)
  val svd : t -> {u : t, s : real array, vt : t}

  (* Symmetric eigendecomposition via cyclic (one-sided) Jacobi rotations. A
     must be square and (numerically) symmetric. Returns {values, vectors}
     where values holds the eigenvalues in ascending order and the columns of
     vectors are the corresponding orthonormal eigenvectors, so that
     A * vectors = vectors * diag(values). Raises Dim if A is not square or not
     symmetric. *)
  val eigSym : t -> {values : real array, vectors : t}

  (* Least-squares solution of an overdetermined system: the x that minimises
     ‖A x - b‖₂ for an m x n matrix A with m >= n and full column rank, solved
     via QR. b is given as a list of length rows A; the result has length
     cols A. Raises Dim on a shape mismatch, Singular if A is rank-deficient. *)
  val lstsq : t -> real list -> real list

  (* Moore-Penrose pseudoinverse (n x m) via the SVD; defined for any shape and
     rank. Reduces to `inv` for a square invertible matrix. *)
  val pinv : t -> t

  (* Numerical rank: the number of singular values exceeding a tolerance scaled
     by the largest singular value and the matrix dimensions. *)
  val rank : t -> int

  (* ===================================================================
     Additions. Everything above is unchanged.

     Shared rules for what follows:
     - A matrix always has at least one row and one column. Functions whose
       natural result could be empty (`nullSpace`, `range`) return a list of
       vectors instead, and constructors given an empty shape raise Dim.
     - Results never share storage with their arguments, so `update` on one
       matrix never changes another.
     - Vectors are `real vector`, indexed from zero.
     - `eps` (1E~9) remains the relative tolerance of the Jacobi routines and
       of the rank cut-off max (rows, cols) * eps * (largest singular value)
       used by `rank`, `cond`, `pinv` and, below, by `lstsqMinNorm`,
       `nullSpace`, `range` and `projector`. `rankWith` and `pinvWith` take
       the relative cut-off as an argument instead. `qrPivot` applies the
       same factor to the diagonal of r, which is a different test: the two
       ranks can differ when a singular value lies near the cut-off.
     - Scale. The functions below that go through the SVD (`svdValues`,
       `svdFull`, `rankWith`, `pinvWith`, `nullSpace`, `range`, `projector`,
       `lstsqMinNorm`) and the eigenvalue routines (`schur`, `eigvals`) work
       for entries of any magnitude: when the largest entry is outside
       1E~90 .. 1E90 the matrix is first divided by a power of two, which is
       exact, and the result is scaled back. Inside that range they use the
       matrix as it is, and agree bit for bit with `svd`. Entries more than
       about 150 orders of magnitude below the largest act as zero. (The
       older `svd`, `rank`, `cond`, `pinv`, `norm2` and `eigSym` are not
       rescaled and need entries between about 1E~150 and 1E150.)
     - A shape whose number of entries does not fit an int raises Dim.
     =================================================================== *)

  (* --- structure: building, slicing, stacking --- *)

  (* tabulate (r, c, f) : entry (i, j) is f (i, j). f is called once per
     entry, in row-major order. Raises Dim unless r, c > 0. *)
  val tabulate : int * int * (int * int -> real) -> t
  (* fromVector (r, c, v) : the r x c matrix whose row-major entries are v.
     Raises Dim unless r, c > 0 and v has exactly r * c entries. *)
  val fromVector : int * int * real vector -> t
  (* All entries in row-major order; fromVector (rows m, cols m, toVector m)
     rebuilds m. *)
  val toVector : t -> real vector
  (* A fresh matrix with the same entries. *)
  val copy : t -> t
  (* row (m, i) / col (m, j) : one row or column. Raise Dim if out of range. *)
  val row : t * int -> real vector
  val col : t * int -> real vector
  (* The rows x cols block whose top-left entry is (row, col). Raises Dim if
     the block is empty or does not lie inside the matrix. *)
  val submatrix : t * {row : int, col : int, rows : int, cols : int} -> t
  (* Side by side (equal row counts) / one above the other (equal column
     counts). Raise Dim on an empty list or a mismatch. *)
  val hstack : t list -> t
  val vstack : t list -> t
  (* The main diagonal, of length min (rows, cols). *)
  val diag : t -> real vector
  (* The square matrix with the given diagonal and zeros elsewhere. Raises Dim
     on an empty vector. *)
  val fromDiag : real vector -> t
  (* The matrix whose columns are the given vectors, in order. Raises Dim on
     an empty list, an empty vector, or vectors of different lengths. *)
  val fromCols : real vector list -> t

  (* --- element-wise --- *)

  val map  : (real -> real) -> t -> t
  (* mapi f : like map, f also receiving the row and column. *)
  val mapi : (int * int * real -> real) -> t -> t
  (* Fold / iterate over the entries in row-major order. *)
  val foldl : (real * 'a -> 'a) -> 'a -> t -> 'a
  val app   : (real -> unit) -> t -> unit
  val neg   : t -> t
  (* Entry-by-entry product; operands must share dimensions, else Dim. *)
  val hadamard : t * t -> t
  (* equalWithin tol (a, b) : same shape, and every pair of entries is either
     equal or differs by at most tol. false, never an exception, for a shape
     mismatch; a NaN entry is equal to nothing. *)
  val equalWithin : real -> t * t -> bool
  (* isSymmetric tol m : m is square and m (i, j), m (j, i) agree as in
     equalWithin for all i, j. *)
  val isSymmetric : real -> t -> bool
  val isSquare : t -> bool

  (* --- vectors --- *)

  structure Vec :
  sig
    (* Sum of products. Raises Dim if the lengths differ; 0.0 when empty. *)
    val dot     : real vector * real vector -> real
    (* Euclidean length, computed without overflow or underflow of the
       squares. NaN if any entry is NaN. *)
    val norm2   : real vector -> real
    (* Largest absolute entry (0.0 when empty). NaN if any entry is NaN. *)
    val normInf : real vector -> real
    val scale   : real -> real vector -> real vector
    (* axpy (s, x, y) = s * x + y. Raises Dim if the lengths differ. *)
    val axpy    : real * real vector * real vector -> real vector
    (* outer (x, y) : the matrix with entry (i, j) = x_i * y_j. Raises Dim if
       either vector is empty. *)
    val outer   : real vector * real vector -> t
  end

  (* mulVec (a, x) = a * x and vecMul (x, a) = xᵀ * a. Raise Dim when the
     vector length does not match cols a / rows a. *)
  val mulVec : t * real vector -> real vector
  val vecMul : real vector * t -> real vector
  (* `solve` on vectors: the same factorisation, checks and exceptions. *)
  val solveVec : t -> real vector -> real vector

  (* Kronecker product: (rows a * rows b) x (cols a * cols b), entry
     (i * rows b + k, j * cols b + l) = a (i, j) * b (k, l). *)
  val kron : t * t -> t
  (* pow (a, k) : the k-th power of a square matrix by repeated squaring.
     pow (a, 0) is the identity, pow (a, 1) a copy of a; k < 0 gives the power of `inv a`, raising
     Singular if a has no inverse. Raises Dim if a is not square. *)
  val pow : t * int -> t

  (* --- reusable LU factorisation, matrix right-hand sides --- *)

  (* A factorisation P*A = L*U kept for reuse: one O(n^3) luFactor, then each
     luSolve column costs O(n^2). *)
  type luFact
  (* Never raises Singular (like `lu`); raises Dim if A is not square. *)
  val luFactor : t -> luFact
  (* luSolve f b : X with A * X = B, for an n x k right-hand side. Raises Dim
     if rows b <> n and Singular exactly when `solve` would. Each column of
     the result equals what `solve` returns for that column. *)
  val luSolve : luFact -> t -> t
  (* The same value as `det`. *)
  val luDet : luFact -> real
  (* The same value as `inv`; raises Singular exactly when `inv` would. *)
  val luInv : luFact -> t
  (* solveMany (a, b) = luSolve (luFactor a) b. *)
  val solveMany : t * t -> t

  (* Determinant as a sign and a logarithm, for when `det` would overflow or
     underflow: det a = sign * exp logAbs with sign = 1.0 or ~1.0. An exactly
     singular factorisation gives {sign = 0.0, logAbs = Real.negInf}. Raises
     Dim if a is not square. *)
  val logDet : t -> {sign : real, logAbs : real}

  (* Triangular solves T * X = B by substitution, B being n x k. solveLower
     reads only the lower triangle of T (diagonal included), solveUpper only
     the upper. The Unit variants take every diagonal entry as 1 and do not
     read the diagonal. Raise Dim if T is not square or rows b <> n, and
     Singular if a diagonal entry that is used is exactly zero. *)
  val solveLower     : t * t -> t
  val solveUpper     : t * t -> t
  val solveLowerUnit : t * t -> t
  val solveUpperUnit : t * t -> t

  (* choleskySolve l b : X with (L * Lᵀ) * X = B, given the factor L returned
     by `cholesky` (only its lower triangle is read). Shape and zero-diagonal
     errors as for solveLower. *)
  val choleskySolve : t -> t -> t

  (* --- Householder QR for any shape and rank --- *)

  (* These never raise: a rank-deficient matrix simply gets zeros on the
     diagonal of r. With p = min (rows, cols):
       qrThin a = {q, r}: q is m x p with orthonormal columns, r is p x n
                          upper-trapezoidal, q * r = a.
       qrFull a = {q, r}: q is m x m orthogonal, r is m x n, q * r = a.
     The diagonal of r is never negative, so for a matrix of full column rank
     qrThin agrees with `qr` up to rounding. `qr` itself is unchanged. *)
  val qrThin : t -> {q : t, r : t}
  val qrFull : t -> {q : t, r : t}
  (* qrApplyT a b : transpose q * b for the q of `qrFull a`, computed from the
     Householder reflectors without forming q. Raises Dim if rows b <> rows a. *)
  val qrApplyT : t -> t -> t

  (* QR with column pivoting, a * P = q * r, where column j of a * P is column
     perm.[j] of a. q and r have the shapes of qrThin; the diagonal of r is
     non-negative and non-increasing. rank counts the diagonal entries above
     max (rows, cols) * eps times the first, the cut-off `rank` applies to
     singular values. *)
  val qrPivot : t -> {q : t, r : t, perm : int vector, rank : int}

  (* The q of qrThin: orthonormal columns that span the column space of a
     when a has full column rank. Use `range` when the rank may be lower. *)
  val orthonormalize : t -> t

  (* Least squares for any shape and rank: among the minimisers of
     ‖a x - b‖₂, the one of smallest ‖x‖₂ (through the SVD; singular values
     at or below the cut-off of `rank` are treated as zero). Also returns the
     rank used and the residual norm ‖a x - b‖₂. Raises Dim if the length of
     b is not rows a. When rank a = cols a, x agrees with `lstsq`; `lstsq`
     also accepts matrices that `rank` calls deficient (condition number
     above about 1 / (max (rows, cols) * eps)), and there the two differ. *)
  val lstsqMinNorm : t -> real list -> {x : real list, rank : int, residual : real}

  (* --- more from the SVD --- *)

  (* The singular values of `svd`, in descending order, without building u
     and vt. *)
  val svdValues : t -> real vector
  (* Full decomposition: u is m x m and vt is n x n, both orthogonal, and s
     has length min (m, n); a = u * S * vt with S the m x n matrix carrying s
     on its diagonal. The leading columns of u and rows of vt are those of
     `svd`. *)
  val svdFull : t -> {u : t, s : real vector, vt : t}
  (* rankWith rtol / pinvWith rtol : as `rank` / `pinv`, but a singular value
     counts as non-zero when it exceeds rtol times the largest one (and is
     not zero). `rank` and `pinv` use rtol = max (rows, cols) * eps. *)
  val rankWith : real -> t -> int
  val pinvWith : real -> t -> t
  (* Orthonormal bases, with the rank decided as in `rank`: nullSpace a has
     cols a - rank a vectors x with a * x = 0; range a has rank a vectors
     spanning the column space. Either list may be empty. *)
  val nullSpace : t -> real vector list
  val range : t -> real vector list
  (* The orthogonal projector onto the column space: rows a x rows a,
     symmetric, idempotent, with trace = rank a. *)
  val projector : t -> t

  (* --- eigenvalues of a general matrix --- *)

  (* Raised by `schur` and `eigvals` when the QR iteration has not converged
     after 30 * n steps. A matrix holding NaN or an infinity ends this way or
     yields NaN results. Convergence is not proven for every finite matrix,
     so callers should be ready for it, but none of several hundred thousand
     random and structured test matrices of order 1 to 12 raised it. *)
  exception NoConvergence

  (* balance a = {b, scale} : b = D⁻¹ * a * D for the diagonal matrix D with
     diagonal `scale`, chosen so that each row of b has a 1-norm close to that
     of its column. The entries of scale are powers of two, so b has exactly
     the eigenvalues of a. Raises Dim if a is not square. *)
  val balance : t -> {b : t, scale : real vector}
  (* hessenberg a = {h, q} : h is upper Hessenberg (zero below the first
     subdiagonal), q is orthogonal, and a = q * h * transpose q. Raises Dim if
     a is not square. *)
  val hessenberg : t -> {h : t, q : t}
  (* Real Schur form by Francis' implicit double-shift QR iteration:
     schur a = {t, z} with z orthogonal, a = z * t * transpose z, and t
     quasi upper-triangular: zero below the first subdiagonal, each real
     eigenvalue a 1 x 1 diagonal block, and each complex-conjugate pair a
     2 x 2 diagonal block. Raises Dim if a is not square. *)
  val schur : t -> {t : t, z : t}
  (* All n eigenvalues as (real part, imaginary part), complex ones in
     conjugate pairs; ordered by descending modulus, then descending real
     part, then descending imaginary part, so the member of a pair with the
     positive imaginary part comes first. Eigenvalues whose moduli agree only
     up to rounding (1 and ~1, say) may come in either order. The matrix is
     balanced first. Raises Dim if a is not square. *)
  val eigvals : t -> (real * real) vector

  (* --- text --- *)

  (* One line per row, entries separated by one space, no trailing newline.

     toString writes each entry with the fewest significant digits that read
     back as exactly the same real (at most 17): as an integer or plain
     decimal when the value is between 1E-7 and 1E21 ("3", "-0.25", "1500"),
     otherwise as d.dddE[-]x ("1.5E-10", "1E21"). The sign is "-"; zero
     prints as "0" and negative zero as "-0"; special values are "nan", "inf"
     and "-inf". The digits are computed by this library in integer
     arithmetic, not by the compiler's Real.toString, so the text is the same
     on every compiler.

     fmt f applies Real.fmt f to each entry with "-" where SML writes "~",
     and no sign at all on a value that prints as zero ("0.00", never
     "-0.00"). The digits are the compiler's: StringCvt.SCI gave the same
     text on MLton and Poly/ML for every value tried, and so did FIX below
     about 1E90 (Poly/ML shortens very long FIX output); GEN and EXACT follow
     each compiler's own layout ("1" against "1.0"). Use toString where the
     text must not depend on the compiler. *)
  val toString : t -> string
  val fmt : StringCvt.realfmt -> t -> string

  (* Read the text form back. Each line is a row; entries are separated by
     spaces or tabs (a carriage return also counts as a blank, so CR LF line
     ends are accepted). An entry is  [sign] digits [. digits] [E [sign] digits],
     "nan", or [sign] "inf", where sign is "-", "~" or "+" and the exponent
     marker may be lower case. Numbers are rounded correctly to the nearest
     real (out-of-range ones to inf or 0).

     fromString accepts the whole string or nothing: NONE for an empty
     string, a blank line, rows of different lengths, or any entry that is
     not a complete number ("1.5x", "1.", ".5", "0x10"). One newline after the
     last row is allowed. A number written with more than 100000 digits is
     refused. fromString (toString m) is SOME of a matrix with exactly the
     entries of m, the sign of a negative zero included (NaN entries stay
     NaN).

     scan reads rows up to the end of the stream or up to a line holding no
     entry, which is left unread; it fails on a ragged or malformed row. *)
  val fromString : string -> t option
  val scan : (char, 'a) StringCvt.reader -> (t, 'a) StringCvt.reader
end
