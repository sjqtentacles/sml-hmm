(* matrix.sml

   Dense real linear algebra over general m x n matrices. See matrix.sig for
   the contract. Storage is a flat `real array` in row-major order plus the
   row/column counts: entry (i, j) lives at flat index i * c + j. *)

structure Matrix :> MATRIX =
struct
  exception Dim of string
  exception Singular

  val eps = 1E~9

  (* Double-precision machine epsilon, 2^~52. *)
  val macheps = 1.0 / 4503599627370496.0

  (* Size of the rounding error left in a dimension-n reduction of data of
     magnitude `scale`. *)
  fun roundoff (n, scale) = Real.fromInt n * macheps * scale

  (* Largest LU or Cholesky pivot attributed to rounding error alone. Earlier
     small pivots amplify the error, so about 3% of small singular integer
     matrices leave a pivot above `roundoff` itself; the factor covers them. *)
  fun pivotTol (n, scale) = 100.0 * roundoff (n, scale)

  (* A matrix is its row count, column count, and a row-major data array. *)
  type t = {r : int, c : int, a : real array}

  fun rows ({r, ...} : t) = r
  fun cols ({c, ...} : t) = c

  fun idx (c, i, j) = i * c + j

  fun checkIndex ({r, c, ...} : t, i, j) =
    if i < 0 orelse i >= r orelse j < 0 orelse j >= c then
      raise Dim ("index (" ^ Int.toString i ^ ", " ^ Int.toString j ^
                 ") out of range for " ^ Int.toString r ^ "x" ^ Int.toString c)
    else ()

  fun sub (m as {c, a, ...} : t, i, j) =
    (checkIndex (m, i, j); Array.sub (a, idx (c, i, j)))

  fun update (m as {c, a, ...} : t, i, j, x) =
    (checkIndex (m, i, j); Array.update (a, idx (c, i, j), x))

  (* --- construction --- *)

  fun make (r, c) x =
    if r <= 0 orelse c <= 0 then
      raise Dim ("make: non-positive dimension " ^
                 Int.toString r ^ "x" ^ Int.toString c)
    else {r = r, c = c, a = Array.array (r * c, x)}

  fun zeros (r, c) = make (r, c) 0.0

  fun identity n =
    let
      val m = zeros (n, n)
      val {a, ...} = m
      fun loop i = if i >= n then () else (Array.update (a, idx (n, i, i), 1.0); loop (i + 1))
    in
      loop 0; m
    end

  fun fromRows rs =
    let
      val r = List.length rs
      val () = if r = 0 then raise Dim "fromRows: empty matrix" else ()
      val c = List.length (List.hd rs)
      val () = if c = 0 then raise Dim "fromRows: empty row" else ()
      val () =
        List.app
          (fn row =>
             if List.length row <> c then
               raise Dim "fromRows: ragged rows"
             else ())
          rs
      val a = Array.array (r * c, 0.0)
      val _ =
        List.foldl
          (fn (row, i) =>
             (ignore (List.foldl
                (fn (x, j) => (Array.update (a, idx (c, i, j), x); j + 1))
                0 row);
              i + 1))
          0 rs
    in
      {r = r, c = c, a = a}
    end

  fun toRows ({r, c, a} : t) =
    List.tabulate
      (r, fn i => List.tabulate (c, fn j => Array.sub (a, idx (c, i, j))))

  (* --- arithmetic --- *)

  fun sameShape (x : t, y : t) = rows x = rows y andalso cols x = cols y

  fun zipWith name f (x as {r, c, a} : t, y : t) =
    if not (sameShape (x, y)) then
      raise Dim (name ^ ": shape mismatch " ^
                 Int.toString (rows x) ^ "x" ^ Int.toString (cols x) ^ " vs " ^
                 Int.toString (rows y) ^ "x" ^ Int.toString (cols y))
    else
      let
        val {a = b, ...} = y
        val out = Array.array (r * c, 0.0)
        fun loop k =
          if k >= r * c then ()
          else (Array.update (out, k, f (Array.sub (a, k), Array.sub (b, k)));
                loop (k + 1))
      in
        loop 0; {r = r, c = c, a = out}
      end

  fun add (x, y) = zipWith "add" (op +) (x, y)
  fun sub' (x, y) = zipWith "sub'" (op -) (x, y)

  fun scale s ({r, c, a} : t) =
    let
      val out = Array.array (r * c, 0.0)
      fun loop k =
        if k >= r * c then ()
        else (Array.update (out, k, s * Array.sub (a, k)); loop (k + 1))
    in
      loop 0; {r = r, c = c, a = out}
    end

  fun transpose ({r, c, a} : t) =
    let
      val out = Array.array (r * c, 0.0)
      fun loop (i, j) =
        if i >= r then ()
        else if j >= c then loop (i + 1, 0)
        else (Array.update (out, idx (r, j, i), Array.sub (a, idx (c, i, j)));
              loop (i, j + 1))
    in
      loop (0, 0); {r = c, c = r, a = out}
    end

  fun mul (x as {r = rx, c = cx, a = ax} : t, y as {r = ry, c = cy, a = ay} : t) =
    if cx <> ry then
      raise Dim ("mul: inner dimensions disagree " ^
                 Int.toString rx ^ "x" ^ Int.toString cx ^ " * " ^
                 Int.toString ry ^ "x" ^ Int.toString cy)
    else
      let
        val out = Array.array (rx * cy, 0.0)
        (* i-k-j order: the inner loop walks row k of y and row i of the
           result contiguously. Each entry still accumulates its terms in
           ascending k, starting from 0.0. *)
        fun jloop (io, ko, aik, j) =
          if j >= cy then ()
          else (Array.update (out, io + j,
                  Array.sub (out, io + j) + aik * Array.sub (ay, ko + j));
                jloop (io, ko, aik, j + 1))
        fun kloop (i, k) =
          if k >= cx then ()
          else (jloop (i * cy, k * cy, Array.sub (ax, i * cx + k), 0);
                kloop (i, k + 1))
        fun iloop i = if i >= rx then () else (kloop (i, 0); iloop (i + 1))
      in
        iloop 0; {r = rx, c = cy, a = out}
      end

  (* --- LU with partial pivoting --- *)

  fun requireSquare name (m : t) =
    if rows m <> cols m then
      raise Dim (name ^ ": matrix is not square (" ^
                 Int.toString (rows m) ^ "x" ^ Int.toString (cols m) ^ ")")
    else rows m

  (* Returns (lu, perm, sign): `lu` is a fresh n x n array holding L (below the
     diagonal, unit diagonal implied) and U (on and above the diagonal) packed
     together; `perm` maps result row -> original row; `sign` is the
     permutation parity. Does not raise on singular input; a zero pivot simply
     yields a zero on U's diagonal. *)
  fun factor (m : t) =
    let
      val n = requireSquare "lu" m
      val {a = src, ...} = m
      val a = Array.tabulate (n * n, fn k => Array.sub (src, k))
      val perm = Array.tabulate (n, fn i => i)
      val sign = ref 1.0
      fun get (i, j) = Array.sub (a, idx (n, i, j))
      fun set (i, j, x) = Array.update (a, idx (n, i, j), x)
      fun swapRows (p, q) =
        if p = q then ()
        else
          let
            fun swap j =
              if j >= n then ()
              else
                let val t = get (p, j)
                in set (p, j, get (q, j)); set (q, j, t); swap (j + 1) end
            val () = swap 0
            val tp = Array.sub (perm, p)
          in
            Array.update (perm, p, Array.sub (perm, q));
            Array.update (perm, q, tp);
            sign := ~ (!sign)
          end
      fun pivot k =
        let
          fun best (i, bi, bv) =
            if i >= n then bi
            else
              let val v = Real.abs (get (i, k))
              in if v > bv then best (i + 1, i, v) else best (i + 1, bi, bv) end
        in
          best (k + 1, k, Real.abs (get (k, k)))
        end
      fun eliminate k =
        if k >= n then ()
        else
          let
            val () = swapRows (k, pivot k)
            val pivv = get (k, k)
          in
            (* An exactly zero pivot means the column is already eliminated.
               Any other pivot, however small, must be used: skipping it would
               leave unscaled entries where L is stored. *)
            if Real.== (pivv, 0.0) then eliminate (k + 1)
            else
              let
                fun rowloop i =
                  if i >= n then ()
                  else
                    let
                      val f = get (i, k) / pivv
                      val () = set (i, k, f)
                      fun colloop j =
                        if j >= n then ()
                        else (set (i, j, get (i, j) - f * get (k, j));
                              colloop (j + 1))
                    in
                      colloop (k + 1); rowloop (i + 1)
                    end
              in
                rowloop (k + 1); eliminate (k + 1)
              end
          end
    in
      eliminate 0;
      {n = n, a = a, perm = perm, sign = !sign}
    end

  fun lu (m : t) =
    let
      val {n, a, perm, sign} = factor m
      val L as {a = la, ...} = identity n
      val U as {a = ua, ...} = zeros (n, n)
      fun loop k =
        if k >= n * n then ()
        else
          (if k mod n < k div n then Array.update (la, k, Array.sub (a, k))
           else Array.update (ua, k, Array.sub (a, k));
           loop (k + 1))
      val () = loop 0
    in
      {l = L, u = U, p = perm, sign = sign}
    end

  fun det (m : t) =
    let
      val {n, a, sign, ...} = factor m
      fun prod (i, acc) =
        if i >= n then acc else prod (i + 1, acc * Array.sub (a, idx (n, i, i)))
    in
      sign * prod (0, 1.0)
    end

  (* `factor`, raising Singular if a pivot is zero to within rounding error.
     Each row is measured relative to its own largest entry, and the pivot
     relative to the largest such value in its column, so that scaling rows or
     columns does not make a regular matrix look singular. *)
  fun factorIsSingular (m : t, {n, a, perm, sign = _}) =
    let
      fun largest g =
        let
          fun go (i, best) =
            if i >= n then best else go (i + 1, Real.max (best, g i))
        in
          go (0, 0.0)
        end
      val rowMax =
        Array.tabulate (n, fn i => largest (fn j => Real.abs (sub (m, i, j))))
      fun relative (i, x) = Real.abs x / Array.sub (rowMax, i)
      fun check j =
        if j >= n then false
        else if relative (Array.sub (perm, j), Array.sub (a, idx (n, j, j)))
                <= pivotTol (n, largest (fn i => relative (i, sub (m, i, j))))
        then true
        else check (j + 1)
    in
      Array.exists (fn x => x <= 0.0) rowMax orelse check 0
    end

  fun factorNonsingular (m : t) =
    let val f = factor m
    in if factorIsSingular (m, f) then raise Singular else f end

  (* Solve using a precomputed factorisation against a single right-hand side. *)
  fun solveFactored ({n, a, perm, ...}, b : real array) =
    let
      (* Permute b: y[i] starts as b[perm[i]]. *)
      val y = Array.tabulate (n, fn i => Array.sub (b, Array.sub (perm, i)))
      (* Forward substitution: L y = Pb, unit lower diagonal. *)
      fun fwd i =
        if i >= n then ()
        else
          let
            fun acc (j, s) =
              if j >= i then s
              else acc (j + 1, s + Array.sub (a, idx (n, i, j)) * Array.sub (y, j))
          in
            Array.update (y, i, Array.sub (y, i) - acc (0, 0.0)); fwd (i + 1)
          end
      (* Back substitution: U x = y. *)
      val x = Array.array (n, 0.0)
      fun back i =
        if i < 0 then ()
        else
          let
            fun acc (j, s) =
              if j >= n then s
              else acc (j + 1, s + Array.sub (a, idx (n, i, j)) * Array.sub (x, j))
          in
            Array.update (x, i,
              (Array.sub (y, i) - acc (i + 1, 0.0)) / Array.sub (a, idx (n, i, i)));
            back (i - 1)
          end
    in
      fwd 0; back (n - 1); x
    end

  (* Solve against every column of the n x k matrix b. *)
  fun solveColumns (f as {n, ...} : {n : int, a : real array,
                                    perm : int array, sign : real},
                    {c = k, a = ba, ...} : t) : t =
    let
      val out = Array.array (n * k, 0.0)
      fun column j =
        if j >= k then ()
        else
          let
            val x = solveFactored
                      (f, Array.tabulate (n, fn i => Array.sub (ba, i * k + j)))
            fun store i =
              if i >= n then ()
              else (Array.update (out, i * k + j, Array.sub (x, i));
                    store (i + 1))
          in
            store 0; column (j + 1)
          end
    in
      column 0; {r = n, c = k, a = out}
    end

  fun solve (m : t) b =
    let
      val n = requireSquare "solve" m
      val () =
        if List.length b <> n then
          raise Dim ("solve: rhs length " ^ Int.toString (List.length b) ^
                     " <> matrix size " ^ Int.toString n)
        else ()
      val f = factorNonsingular m
      val bv = Array.fromList b
      val x = solveFactored (f, bv)
    in
      List.tabulate (n, fn i => Array.sub (x, i))
    end

  fun inv (m : t) =
    let
      val n = requireSquare "inv" m
      val f = factorNonsingular m
    in
      solveColumns (f, identity n)
    end

  (* --- QR via classical Gram-Schmidt with one reorthogonalisation pass --- *)

  fun qr (m : t) =
    let
      val mm = rows m
      val nn = cols m
      val () =
        if mm < nn then
          raise Dim ("qr: needs rows >= cols, got " ^
                     Int.toString mm ^ "x" ^ Int.toString nn)
        else ()
      val Q = zeros (mm, nn)
      val R = zeros (nn, nn)
      val {a = qa, ...} = Q
      val {a = ra, ...} = R
      val {a = ma, ...} = m
      fun colDot (Acol, Bcol) =
        let
          fun acc (i, s) =
            if i >= mm then s
            else acc (i + 1, s + Array.sub (qa, i * nn + Acol)
                                 * Array.sub (qa, i * nn + Bcol))
        in
          acc (0, 0.0)
        end
      (* Copy column j of A into column j of Q to start. *)
      fun initCol j =
        let
          fun go i =
            if i >= mm then ()
            else (Array.update (qa, i * nn + j, Array.sub (ma, i * nn + j));
                  go (i + 1))
        in
          go 0
        end
      (* Subtract projection onto already-orthonormal column k, accumulating
         the coefficient into R[k,j]. *)
      fun project (j, k) =
        let
          val d = colDot (k, j)
          val () = Array.update (ra, k * nn + j, Array.sub (ra, k * nn + j) + d)
          fun go i =
            if i >= mm then ()
            else (Array.update (qa, i * nn + j,
                    Array.sub (qa, i * nn + j) - d * Array.sub (qa, i * nn + k));
                  go (i + 1))
        in
          go 0
        end
      fun norm j = Math.sqrt (colDot (j, j))
      fun gs j =
        if j >= nn then ()
        else
          let
            val () = initCol j
            val tol = roundoff (mm, norm j)
            (* Two passes of orthogonalisation against columns 0..j-1. *)
            fun pass k = if k >= j then () else (project (j, k); pass (k + 1))
            val () = pass 0
            val () = pass 0
            val nj = norm j
            val () = if nj <= tol then raise Singular else ()
            val () = Array.update (ra, j * nn + j, nj)
            fun normalise i =
              if i >= mm then ()
              else (Array.update (qa, i * nn + j, Array.sub (qa, i * nn + j) / nj);
                    normalise (i + 1))
            val () = normalise 0
          in
            gs (j + 1)
          end
    in
      gs 0; {q = Q, r = R}
    end

  (* --- scalar summaries and norms --- *)

  fun trace (m : t) =
    let
      val n = requireSquare "trace" m
      fun acc (i, s) = if i >= n then s else acc (i + 1, s + sub (m, i, i))
    in
      acc (0, 0.0)
    end

  (* Real.max drops a NaN argument; this keeps it. *)
  fun maxOrNan (x, y) = if Real.isNan x orelse x >= y then x else y

  fun norm1 (m : t) =
    let
      val r = rows m and c = cols m
      fun colSum j =
        let fun acc (i, s) = if i >= r then s
                             else acc (i + 1, s + Real.abs (sub (m, i, j)))
        in acc (0, 0.0) end
      fun loop (j, best) = if j >= c then best
                           else loop (j + 1, maxOrNan (best, colSum j))
    in
      loop (0, 0.0)
    end

  fun normInf (m : t) =
    let
      val r = rows m and c = cols m
      fun rowSum i =
        let fun acc (j, s) = if j >= c then s
                             else acc (j + 1, s + Real.abs (sub (m, i, j)))
        in acc (0, 0.0) end
      fun loop (i, best) = if i >= r then best
                           else loop (i + 1, maxOrNan (best, rowSum i))
    in
      loop (0, 0.0)
    end

  fun normFro ({r, c, a} : t) =
    let
      fun acc (k, s) =
        if k >= r * c then s
        else let val x = Array.sub (a, k) in acc (k + 1, s + x * x) end
    in
      Math.sqrt (acc (0, 0.0))
    end

  (* --- Cholesky (Cholesky-Banachiewicz), lower triangle of A only --- *)

  fun cholesky (m : t) =
    let
      val n = requireSquare "cholesky" m
      val L = zeros (n, n)
      (* Unchecked access: every index below is in range by construction. *)
      fun sub ({a, ...} : t, i, j) = Array.sub (a, i * n + j)
      fun update ({a, ...} : t, i, j, x) = Array.update (a, i * n + j, x)
      fun col j =
        if j >= n then ()
        else
          let
            fun dacc (k, s) =
              if k >= j then s
              else dacc (k + 1, s + sub (L, j, k) * sub (L, j, k))
            val ajj = sub (m, j, j)
            val d = ajj - dacc (0, 0.0)
            val () = if d <= pivotTol (n, Real.abs ajj) then raise Singular else ()
            val ljj = Math.sqrt d
            val () = update (L, j, j, ljj)
            fun row i =
              if i >= n then ()
              else
                let
                  fun acc (k, s) =
                    if k >= j then s
                    else acc (k + 1, s + sub (L, i, k) * sub (L, j, k))
                in
                  update (L, i, j, (sub (m, i, j) - acc (0, 0.0)) / ljj);
                  row (i + 1)
                end
          in
            row (j + 1); col (j + 1)
          end
    in
      col 0; L
    end

  (* --- shared helpers for the Jacobi routines --- *)

  fun copyMat (m as {r, c, a} : t) : t =
    {r = r, c = c, a = Array.tabulate (r * c, fn k => Array.sub (a, k))}

  (* Rotate columns p and q of X (which has `rr` rows) by the Givens factors
     (cs, sn): new col p = cs*p - sn*q, new col q = sn*p + cs*q. This realises
     the right-multiplication X <- X J with J = [[cs, sn], [~sn, cs]]. *)
  fun rotateCols ({c, a, ...} : t, rr, p, q, cs, sn) =
    let
      fun loop i =
        if i >= rr then ()
        else
          let
            val ip = i * c + p and iq = i * c + q
            val xip = Array.sub (a, ip) and xiq = Array.sub (a, iq)
          in
            Array.update (a, ip, cs * xip - sn * xiq);
            Array.update (a, iq, sn * xip + cs * xiq);
            loop (i + 1)
          end
    in
      loop 0
    end

  (* Sum over indices 0..rr-1 of X[i][p] * X[i][q]. *)
  fun colDot ({c, a, ...} : t, rr, p, q) =
    let fun acc (i, s) =
          if i >= rr then s
          else acc (i + 1, s + Array.sub (a, i * c + p) * Array.sub (a, i * c + q))
    in acc (0, 0.0) end

  (* Stable sort of the indices 0..n-1; `precedes (i, j)` is true when index i
     should come before index j. Equal keys keep ascending index order, so the
     result is deterministic. *)
  fun sortIndices (n, precedes) =
    let
      fun insert (x, []) = [x]
        | insert (x, y :: ys) =
            if precedes (x, y) then x :: y :: ys else y :: insert (x, ys)
      fun build (i, acc) = if i >= n then acc else build (i + 1, insert (i, acc))
    in
      build (0, [])
    end

  (* --- one-sided Jacobi SVD --- *)

  val jacobiSweeps = 100

  (* Set column j of the m-row matrix U to a unit vector orthogonal to columns
     0..j-1, which must be orthonormal, with j < m. Unit vectors e_0, e_1, ...
     are orthogonalised in turn (two passes) until one keeps a fair share of
     its length: the squared remainders of all m of them sum to m - j >= 1, so
     some e_i keeps at least 1/m. *)
  fun completeColumn (U : t, m, j) =
    let
      fun project k =
        if k >= j then ()
        else
          let
            val d = colDot (U, m, j, k)
            fun go i =
              if i >= m then ()
              else (update (U, i, j, sub (U, i, j) - d * sub (U, i, k));
                    go (i + 1))
          in
            go 0; project (k + 1)
          end
      fun fill f =
        let fun go i = if i >= m then () else (update (U, i, j, f i); go (i + 1))
        in go 0 end
      fun try e =
        if e >= m then fill (fn _ => 0.0)   (* only if U holds NaNs *)
        else
          let
            val () = fill (fn i => if i = e then 1.0 else 0.0)
            val () = project 0
            val sq = colDot (U, m, j, j)
          in
            if sq > 0.3 / Real.fromInt m then
              let
                val () = project 0
                val len = Math.sqrt (colDot (U, m, j, j))
              in
                fill (fn i => sub (U, i, j) / len)
              end
            else try (e + 1)
          end
    in
      try 0
    end

  (* One-sided Jacobi sweeps on the m x n matrix W (m >= n), in place: on
     return its columns are mutually orthogonal (W converges to U * diag(s)).
     The same rotations are applied to V when one is given; they depend on W
     alone, so leaving V out does not change the singular values. *)
  fun jacobiOrthogonalise (W : t, m, n, V : t option) =
    let
      fun sweep () =
        let
          val rotated = ref false
          fun pairs (p, q) =
            if p >= n - 1 then ()
            else if q >= n then pairs (p + 1, p + 2)
            else
              let
                val alpha = colDot (W, m, p, p)
                val beta = colDot (W, m, q, q)
                val gamma = colDot (W, m, p, q)
              in
                (* Separate square roots: alpha * beta can under- or overflow. *)
                (if alpha > 0.0 andalso beta > 0.0
                    andalso Real.abs gamma
                            > eps * Math.sqrt alpha * Math.sqrt beta
                 then
                   let
                     val tau = (beta - alpha) / (2.0 * gamma)
                     val t = (if tau >= 0.0 then 1.0 else ~1.0)
                             / (Real.abs tau + Math.sqrt (1.0 + tau * tau))
                     val cs = 1.0 / Math.sqrt (1.0 + t * t)
                     val sn = cs * t
                   in
                     rotateCols (W, m, p, q, cs, sn);
                     (case V of
                        SOME v => rotateCols (v, n, p, q, cs, sn)
                      | NONE => ());
                     rotated := true
                   end
                 else ());
                pairs (p, q + 1)
              end
          val () = pairs (0, 1)
        in
          !rotated
        end
      fun loop k = if k >= jacobiSweeps then ()
                   else if sweep () then loop (k + 1) else ()
    in
      loop 0
    end

  (* Operates on an m x n matrix with m >= n. Returns (U, s, V) where U is
     m x n with orthonormal columns, s the length-n singular values in
     descending order, and V the n x n right factor, so A = U diag(s) Vᵀ. *)
  fun svdTall (A : t) =
    let
      val m = rows A and n = cols A
      val W = copyMat A          (* converges to U * diag(s) by columns *)
      val V = identity n
      val () = jacobiOrthogonalise (W, m, n, SOME V)
      val sRaw = Array.tabulate (n, fn j => Math.sqrt (colDot (W, m, j, j)))
      val order = sortIndices (n, fn (i, j) =>
                    Array.sub (sRaw, i) > Array.sub (sRaw, j))
      val ord = Array.fromList order
      val s = Array.tabulate (n, fn j => Array.sub (sRaw, Array.sub (ord, j)))
      val U = zeros (m, n)
      val Vs = zeros (n, n)
      fun count (k, f) =
        let fun go i = if i >= k then () else (f i; go (i + 1)) in go 0 end
      val () =
        count (n,
           fn j =>
             let
               val src = Array.sub (ord, j)
               val sj = Array.sub (sRaw, src)
             in
               (* Zero singular values sort last, so columns 0..j-1 of U are
                  already in place when one needs completing. A column under
                  1E~140 of the largest is treated alike: the rotation angle
                  underflows there, so it may still be parallel to another. *)
               if sj > 1E~140 * Array.sub (s, 0) then
                 count (m, fn i => update (U, i, j, sub (W, i, src) / sj))
               else completeColumn (U, m, j);
               count (n, fn i => update (Vs, i, j, sub (V, i, src)))
             end)
    in
      {u = U, s = s, v = Vs}
    end

  fun svd (A : t) =
    let
      val m = rows A and n = cols A
    in
      if m >= n then
        let val {u, s, v} = svdTall A
        in {u = u, s = s, vt = transpose v} end
      else
        (* A = (Aᵀ)ᵀ: with Aᵀ = U' diag(s) V'ᵀ, A = V' diag(s) U'ᵀ. *)
        let val {u = u', s, v = v'} = svdTall (transpose A)
        in {u = v', s = s, vt = transpose u'} end
    end

  fun svTol (A : t, s : real array) =
    let val k = Array.length s
    in
      if k = 0 then 0.0
      else Array.sub (s, 0)
           * Real.fromInt (Int.max (rows A, cols A)) * eps
    end

  fun norm2 (A : t) =
    let val {s, ...} = svd A
    in if Array.length s = 0 then 0.0 else Array.sub (s, 0) end

  fun cond (A : t) =
    let
      val {s, ...} = svd A
      val k = Array.length s
    in
      if k = 0 then 0.0
      else
        let
          val smax = Array.sub (s, 0)
          val smin = Array.sub (s, k - 1)
        in
          if smin <= svTol (A, s) then Real.posInf else smax / smin
        end
    end

  fun rank (A : t) =
    let
      val {s, ...} = svd A
      val k = Array.length s
      val tol = svTol (A, s)
      fun count (i, acc) =
        if i >= k then acc
        else count (i + 1, if Array.sub (s, i) > tol then acc + 1 else acc)
    in
      count (0, 0)
    end

  fun pinv (A : t) =
    let
      val m = rows A and n = cols A
      val {u, s, vt} = svd A           (* u: m x k, s: k, vt: k x n *)
      val k = Array.length s
      val tol = svTol (A, s)
      val P = zeros (n, m)             (* pinv = V diag(s+) Uᵀ *)
      fun term i =
        if i >= k then ()
        else
          (if Array.sub (s, i) > tol then
             let
               val inv = 1.0 / Array.sub (s, i)
               fun inner (j, l) =
                 if l >= m then ()
                 else (update (P, j, l,
                         sub (P, j, l) + inv * sub (vt, i, j) * sub (u, l, i));
                       inner (j, l + 1))
               fun outer j = if j >= n then () else (inner (j, 0); outer (j + 1))
             in
               outer 0
             end
           else ();
           term (i + 1))
    in
      term 0; P
    end

  (* --- symmetric (cyclic) Jacobi eigendecomposition --- *)

  fun eigSym (A : t) =
    let
      val n = requireSquare "eigSym" A
      fun checkSym (i, j) =
        if i >= n then ()
        else if j >= i then checkSym (i + 1, 0)
        else if Real.abs (sub (A, i, j) - sub (A, j, i))
                > 1E~9 * (1.0 + Real.abs (sub (A, i, j))
                              + Real.abs (sub (A, j, i)))
        then raise Dim "eigSym: matrix is not symmetric"
        else checkSym (i, j + 1)
      val () = checkSym (0, 0)
      val D as {a = da, ...} = copyMat A
      val V = identity n
      val scale = let val f = normFro A in if f <= 0.0 then 1.0 else f end
      val threshold = eps * scale
      fun offNorm () =
        let
          fun acc (i, j, s) =
            if i >= n then s
            else if j >= n then acc (i + 1, 0, s)
            else if i = j then acc (i, j + 1, s)
            else let val x = sub (D, i, j) in acc (i, j + 1, s + x * x) end
        in
          Math.sqrt (acc (0, 0, 0.0))
        end
      (* Rotate (p, q) so D[p][q] becomes 0: D <- Jᵀ D J, V <- V J. *)
      fun rotate (p, q) =
        let
          val dpq = sub (D, p, q)
        in
          if Real.abs dpq <= 0.0 then ()
          else
            let
              val dpp = sub (D, p, p) and dqq = sub (D, q, q)
              val tau = (dqq - dpp) / (2.0 * dpq)
              val t = (if tau >= 0.0 then 1.0 else ~1.0)
                      / (Real.abs tau + Math.sqrt (1.0 + tau * tau))
              val cs = 1.0 / Math.sqrt (1.0 + t * t)
              val sn = cs * t
              (* D J : update columns p, q. *)
              val () = rotateCols (D, n, p, q, cs, sn)
              (* Jᵀ (D J) : update rows p, q from the column-updated D. *)
              fun rowsPQ j =
                if j >= n then ()
                else
                  let
                    val pj = p * n + j and qj = q * n + j
                    val dpj = Array.sub (da, pj) and dqj = Array.sub (da, qj)
                  in
                    Array.update (da, pj, cs * dpj - sn * dqj);
                    Array.update (da, qj, sn * dpj + cs * dqj);
                    rowsPQ (j + 1)
                  end
              val () = rowsPQ 0
              val () = update (D, p, q, 0.0)
              val () = update (D, q, p, 0.0)
            in
              rotateCols (V, n, p, q, cs, sn)
            end
        end
      fun sweepFrom (p, q) =
        if p >= n - 1 then ()
        else if q >= n then sweepFrom (p + 1, p + 2)
        else (rotate (p, q); sweepFrom (p, q + 1))
      fun sweep () = sweepFrom (0, 1)
      fun loop k =
        if k >= jacobiSweeps then ()
        else if offNorm () <= threshold then ()
        else (sweep (); loop (k + 1))
      val () = loop 0
      val raw = Array.tabulate (n, fn i => sub (D, i, i))
      val order = sortIndices (n, fn (i, j) =>
                    Array.sub (raw, i) < Array.sub (raw, j))
      val ord = Array.fromList order
      val values = Array.tabulate (n, fn j => Array.sub (raw, Array.sub (ord, j)))
      val vectors =
        let val {a = va, ...} = V
        in
          {r = n, c = n,
           a = Array.tabulate (n * n, fn k =>
                 Array.sub (va, (k div n) * n + Array.sub (ord, k mod n)))}
        end
    in
      {values = values, vectors = vectors}
    end

  (* --- least squares via QR --- *)

  fun lstsq (m : t) b =
    let
      val mm = rows m and nn = cols m
      val () =
        if List.length b <> mm then
          raise Dim ("lstsq: rhs length " ^ Int.toString (List.length b) ^
                     " <> rows " ^ Int.toString mm)
        else ()
      val {q, r} = qr m
      val bv = Array.fromList b
      (* y = Qᵀ b, length nn. *)
      val y =
        Array.tabulate (nn, fn j =>
          let fun acc (i, s) =
                if i >= mm then s
                else acc (i + 1, s + sub (q, i, j) * Array.sub (bv, i))
          in acc (0, 0.0) end)
      (* Back-substitute R x = y. *)
      val x = Array.array (nn, 0.0)
      fun back i =
        if i < 0 then ()
        else
          let
            fun acc (j, s) =
              if j >= nn then s
              else acc (j + 1, s + sub (r, i, j) * Array.sub (x, j))
            val rii = sub (r, i, i)
          in
            Array.update (x, i, (Array.sub (y, i) - acc (i + 1, 0.0)) / rii);
            back (i - 1)
          end
    in
      back (nn - 1);
      List.tabulate (nn, fn i => Array.sub (x, i))
    end

  (* ===================================================================
     Everything below was added after the original release. Nothing above
     changes meaning; `map`, `app`, `foldl` and the other names that shadow
     Basis or earlier bindings are only bound at the very end.
     =================================================================== *)

  fun for (lo, hi, f) = if lo >= hi then () else (f lo; for (lo + 1, hi, f))
  fun forDown (hi, lo, f) = if hi < lo then () else (f hi; forDown (hi - 1, lo, f))

  fun shapeStr (r, c) = Int.toString r ^ "x" ^ Int.toString c

  fun checkDims name (r, c) =
    if r <= 0 orelse c <= 0 then
      raise Dim (name ^ ": non-positive dimension " ^ shapeStr (r, c))
    else ()

  (* r * c, as Dim rather than Overflow when it does not fit an int. *)
  fun cells name (r, c) =
    r * c handle Overflow =>
      raise Dim (name ^ ": " ^ shapeStr (r, c) ^ " is too large")

  (* x * 2^k, exactly unless the result leaves the double range. The factor
     is applied in two halves because 2^k itself may not be representable. *)
  fun ldexp (x : real, k) =
    let
      fun p2 j = if j > 0 then 2.0 * p2 (j - 1)
                 else if j < 0 then 0.5 * p2 (j + 1) else 1.0
      val h = k div 2
    in
      if k = 0 then x else x * p2 h * p2 (k - h)
    end

  (* The routines added below square or multiply entries, which is only safe
     for magnitudes between about 1E~150 and 1E150. `rescale a` returns
     (a', k) with a = a' * 2^k: k = 0 and a' = a itself when the largest
     entry is between 1E~90 and 1E90, otherwise a' has its largest entry in
     [1, 2). Scaling by a power of two is exact. *)
  fun rescale (A as {r, c, a} : t) : t * int =
    let
      val big = Array.foldl (fn (x, b) => Real.max (b, Real.abs x)) 0.0 a
      fun up (y, k) = if y < 1.0 then up (y * 2.0, k - 1) else (y, k)
      fun down (y, k) = if y >= 2.0 then down (y * 0.5, k + 1) else k
    in
      if big <= 0.0 orelse not (Real.isFinite big)
         orelse (big >= 1E~90 andalso big <= 1E90)
      then (A, 0)
      else
        let val k = down (up (big, 0))
        in ({r = r, c = c,
             a = Array.tabulate (r * c, fn i => ldexp (Array.sub (a, i), ~ k))}, k)
        end
    end

  (* --- structure: building, slicing, stacking --- *)

  fun tabulate (r, c, f) : t =
    (checkDims "tabulate" (r, c);
     {r = r, c = c,
      a = Array.tabulate (cells "tabulate" (r, c), fn k => f (k div c, k mod c))})

  fun fromVector (r, c, v) : t =
    (checkDims "fromVector" (r, c);
     if Vector.length v <> cells "fromVector" (r, c) then
       raise Dim ("fromVector: " ^ Int.toString (Vector.length v) ^
                  " entries for " ^ shapeStr (r, c))
     else {r = r, c = c, a = Array.tabulate (r * c, fn k => Vector.sub (v, k))})

  fun toVector ({a, ...} : t) = Array.vector a

  val copy = copyMat

  fun row ({r, c, a} : t, i) =
    if i < 0 orelse i >= r then
      raise Dim ("row: index " ^ Int.toString i ^ " out of range for " ^
                 shapeStr (r, c))
    else Vector.tabulate (c, fn j => Array.sub (a, i * c + j))

  fun col ({r, c, a} : t, j) =
    if j < 0 orelse j >= c then
      raise Dim ("col: index " ^ Int.toString j ^ " out of range for " ^
                 shapeStr (r, c))
    else Vector.tabulate (r, fn i => Array.sub (a, i * c + j))

  fun submatrix ({r, c, a} : t, {row = r0, col = c0, rows = nr, cols = nc}) : t =
    (* `r0 > r - nr` rather than `r0 + nr > r`: the sum could overflow. *)
    if nr <= 0 orelse nc <= 0 orelse r0 < 0 orelse c0 < 0
       orelse nr > r orelse nc > c orelse r0 > r - nr orelse c0 > c - nc
    then
      raise Dim ("submatrix: block " ^ shapeStr (nr, nc) ^ " at (" ^
                 Int.toString r0 ^ ", " ^ Int.toString c0 ^
                 ") does not fit in " ^ shapeStr (r, c))
    else
      {r = nr, c = nc,
       a = Array.tabulate (nr * nc, fn k =>
             Array.sub (a, (r0 + k div nc) * c + c0 + k mod nc))}

  fun hstack ([] : t list) : t = raise Dim "hstack: empty list"
    | hstack (ms as ({r, ...} : t) :: _) =
        let
          val () =
            List.app
              (fn m : t =>
                 if #r m <> r then
                   raise Dim ("hstack: row counts differ (" ^ Int.toString r ^
                              " vs " ^ Int.toString (#r m) ^ ")")
                 else ())
              ms
          val total = List.foldl (fn (m : t, s) => s + #c m) 0 ms
                      handle Overflow => raise Dim "hstack: too many columns"
          val out = Array.array (cells "hstack" (r, total), 0.0)
          fun place ([], _) = ()
            | place (({c, a, ...} : t) :: rest, off) =
                (for (0, r * c, fn k =>
                   Array.update (out, (k div c) * total + off + k mod c,
                                 Array.sub (a, k)));
                 place (rest, off + c))
        in
          place (ms, 0); {r = r, c = total, a = out}
        end

  fun vstack ([] : t list) : t = raise Dim "vstack: empty list"
    | vstack (ms as ({c, ...} : t) :: _) =
        let
          val () =
            List.app
              (fn m : t =>
                 if #c m <> c then
                   raise Dim ("vstack: column counts differ (" ^
                              Int.toString c ^ " vs " ^ Int.toString (#c m) ^ ")")
                 else ())
              ms
          val total = List.foldl (fn (m : t, s) => s + #r m) 0 ms
                      handle Overflow => raise Dim "vstack: too many rows"
          val out = Array.array (cells "vstack" (total, c), 0.0)
          fun place ([], _) = ()
            | place (({r, a, ...} : t) :: rest, off) =
                (Array.copy {src = a, dst = out, di = off * c};
                 place (rest, off + r))
        in
          place (ms, 0); {r = total, c = c, a = out}
        end

  fun diag ({r, c, a} : t) =
    Vector.tabulate (Int.min (r, c), fn i => Array.sub (a, i * c + i))

  fun fromDiag v : t =
    let val n = Vector.length v
    in
      if n = 0 then raise Dim "fromDiag: empty vector"
      else {r = n, c = n,
            a = Array.tabulate (n * n, fn k =>
                  if k div n = k mod n then Vector.sub (v, k div n) else 0.0)}
    end

  fun fromCols ([] : real vector list) : t = raise Dim "fromCols: empty list"
    | fromCols (vs as v0 :: _) =
        let
          val r = Vector.length v0
          val c = List.length vs
          val () = if r = 0 then raise Dim "fromCols: empty column" else ()
          val () =
            List.app
              (fn v => if Vector.length v <> r
                       then raise Dim "fromCols: ragged columns" else ())
              vs
          val out = Array.array (r * c, 0.0)
          val _ =
            List.foldl
              (fn (v, j) =>
                 (Vector.appi (fn (i, x) => Array.update (out, i * c + j, x)) v;
                  j + 1))
              0 vs
        in
          {r = r, c = c, a = out}
        end

  (* --- element-wise --- *)

  fun mapMat f ({r, c, a} : t) : t =
    {r = r, c = c, a = Array.tabulate (r * c, fn k => f (Array.sub (a, k)))}

  fun mapi f ({r, c, a} : t) : t =
    {r = r, c = c,
     a = Array.tabulate (r * c, fn k => f (k div c, k mod c, Array.sub (a, k)))}

  fun foldlMat f init ({a, ...} : t) = Array.foldl f init a
  fun appMat f ({a, ...} : t) = Array.app f a

  fun neg m = mapMat ~ m

  fun hadamard (x, y) = zipWith "hadamard" (op * ) (x, y)

  fun isSquare ({r, c, ...} : t) = r = c

  fun closeTo tol (x : real, y) = Real.== (x, y) orelse Real.abs (x - y) <= tol

  fun equalWithin tol (x as {r, c, a} : t, y as {a = b, ...} : t) =
    sameShape (x, y) andalso
    let
      fun go k = k >= r * c
                 orelse (closeTo tol (Array.sub (a, k), Array.sub (b, k))
                         andalso go (k + 1))
    in
      go 0
    end

  fun isSymmetric tol ({r, c, a} : t) =
    r = c andalso
    let
      fun go (i, j) =
        if i >= r then true
        else if j >= i then
          (* the diagonal only fails when it holds a NaN *)
          not (Real.isNan (Array.sub (a, i * c + i))) andalso go (i + 1, 0)
        else closeTo tol (Array.sub (a, i * c + j), Array.sub (a, j * c + i))
             andalso go (i, j + 1)
    in
      go (0, 0)
    end

  (* --- vectors --- *)

  structure Vec =
  struct
    fun sameLength name (x : real vector, y : real vector) =
      if Vector.length x <> Vector.length y then
        raise Dim ("Vec." ^ name ^ ": lengths " ^ Int.toString (Vector.length x)
                   ^ " and " ^ Int.toString (Vector.length y) ^ " differ")
      else Vector.length x

    fun dot (x, y) =
      let
        val n = sameLength "dot" (x, y)
        fun go (i, s) =
          if i >= n then s else go (i + 1, s + Vector.sub (x, i) * Vector.sub (y, i))
      in
        go (0, 0.0)
      end

    fun normInf (x : real vector) =
      Vector.foldl (fn (v, best) => maxOrNan (best, Real.abs v)) 0.0 x

    (* Scaled by the largest entry, so squares neither overflow nor vanish. *)
    fun norm2 (x : real vector) =
      let val big = normInf x
      in
        if Real.isNan big orelse Real.== (big, 0.0) orelse not (Real.isFinite big)
        then big
        else
          big * Math.sqrt (Vector.foldl
                             (fn (v, s) => let val w = v / big in s + w * w end)
                             0.0 x)
      end

    fun scale (s : real) (x : real vector) = Vector.map (fn v => s * v) x

    fun axpy (s : real, x, y) =
      let val n = sameLength "axpy" (x, y)
      in Vector.tabulate (n, fn i => s * Vector.sub (x, i) + Vector.sub (y, i)) end

    fun outer (x : real vector, y : real vector) : t =
      let val r = Vector.length x and c = Vector.length y
      in
        if r = 0 orelse c = 0 then raise Dim "Vec.outer: empty vector"
        else {r = r, c = c,
              a = Array.tabulate (cells "Vec.outer" (r, c), fn k =>
                    Vector.sub (x, k div c) * Vector.sub (y, k mod c))}
      end
  end

  fun mulVec ({r, c, a} : t, v : real vector) =
    if Vector.length v <> c then
      raise Dim ("mulVec: vector length " ^ Int.toString (Vector.length v) ^
                 " <> cols " ^ Int.toString c)
    else
      Vector.tabulate (r, fn i =>
        let fun go (j, s) =
              if j >= c then s
              else go (j + 1, s + Array.sub (a, i * c + j) * Vector.sub (v, j))
        in go (0, 0.0) end)

  fun vecMul (v : real vector, {r, c, a} : t) =
    if Vector.length v <> r then
      raise Dim ("vecMul: vector length " ^ Int.toString (Vector.length v) ^
                 " <> rows " ^ Int.toString r)
    else
      Vector.tabulate (c, fn j =>
        let fun go (i, s) =
              if i >= r then s
              else go (i + 1, s + Vector.sub (v, i) * Array.sub (a, i * c + j))
        in go (0, 0.0) end)

  fun solveVec (m : t) (b : real vector) =
    let
      val n = requireSquare "solveVec" m
      val () =
        if Vector.length b <> n then
          raise Dim ("solveVec: rhs length " ^ Int.toString (Vector.length b) ^
                     " <> matrix size " ^ Int.toString n)
        else ()
      val f = factorNonsingular m
    in
      Array.vector
        (solveFactored (f, Array.tabulate (n, fn i => Vector.sub (b, i))))
    end

  fun kron ({r = ra, c = ca, a = xa} : t, {r = rb, c = cb, a = ya} : t) : t =
    let
      val r = cells "kron" (ra, rb) and c = cells "kron" (ca, cb)
    in
      {r = r, c = c,
       a = Array.tabulate (cells "kron" (r, c), fn k =>
             let val i = k div c and j = k mod c
             in
               Array.sub (xa, (i div rb) * ca + j div cb)
               * Array.sub (ya, (i mod rb) * cb + j mod cb)
             end)}
    end

  fun pow (m : t, k) =
    let
      val n = requireSquare "pow" m
      (* acc * base^e for e >= 0, by repeated squaring *)
      fun go (base, e, acc) =
        if e = 0 then acc
        else
          let val acc' = if e mod 2 = 1 then mul (acc, base) else acc
          in if e = 1 then acc' else go (mul (base, base), e div 2, acc') end
      (* base^e for e >= 1. The product never starts from the identity, so
         the first power is the matrix itself even with infinite entries. *)
      fun power (base, e) = go (base, e - 1, copyMat base)
    in
      if k = 0 then identity n
      else if k > 0 then power (m, k)
      else
        (* ~k overflows for the most negative int; ~(k + 1) does not. *)
        let val mi = inv m in go (mi, ~(k + 1), mi) end
    end

  (* --- reusable LU factorisation, matrix right-hand sides --- *)

  type luFact =
    {f : {n : int, a : real array, perm : int array, sign : real},
     singular : bool}

  fun luFactor (m : t) : luFact =
    let
      val _ = requireSquare "luFactor" m
      val f = factor m
    in
      {f = f, singular = factorIsSingular (m, f)}
    end

  fun luSolve ({f, singular} : luFact) (b : t) =
    if rows b <> #n f then
      raise Dim ("luSolve: rhs has " ^ Int.toString (rows b) ^
                 " rows, matrix size is " ^ Int.toString (#n f))
    else if singular then raise Singular
    else solveColumns (f, b)

  fun luDet ({f = {n, a, sign, ...}, ...} : luFact) =
    let fun prod (i, acc) =
          if i >= n then acc else prod (i + 1, acc * Array.sub (a, idx (n, i, i)))
    in sign * prod (0, 1.0) end

  fun luInv ({f, singular} : luFact) =
    if singular then raise Singular else solveColumns (f, identity (#n f))

  fun solveMany (m : t, b : t) =
    let
      val n = requireSquare "solveMany" m
      val () =
        if rows b <> n then
          raise Dim ("solveMany: rhs has " ^ Int.toString (rows b) ^
                     " rows, matrix size is " ^ Int.toString n)
        else ()
    in
      solveColumns (factorNonsingular m, b)
    end

  fun logDet (m : t) =
    let
      val _ = requireSquare "logDet" m
      val {n, a, sign, ...} = factor m
      fun go (i, sg, acc) =
        if i >= n then {sign = sg, logAbs = acc}
        else
          let val d = Array.sub (a, idx (n, i, i))
          in
            if Real.== (d, 0.0) then {sign = 0.0, logAbs = Real.negInf}
            else go (i + 1, if d < 0.0 then ~sg else sg,
                     acc + Math.ln (Real.abs d))
          end
    in
      go (0, sign, 0.0)
    end

  (* Triangular solves T X = B. Only the named triangle of T is read. A zero
     on the diagonal raises Singular unless the diagonal is taken as 1. *)
  fun triSolve name (lower, unitDiag) (t as {a = ta, ...} : t, b as {c = k, a = ba, ...} : t) : t =
    let
      val n = requireSquare name t
      val () =
        if rows b <> n then
          raise Dim (name ^ ": rhs has " ^ Int.toString (rows b) ^
                     " rows, matrix size is " ^ Int.toString n)
        else ()
      val () =
        if unitDiag then ()
        else for (0, n, fn i =>
               if Real.== (Array.sub (ta, i * n + i), 0.0) then raise Singular
               else ())
      val x = Array.tabulate (n * k, fn i => Array.sub (ba, i))
      fun solveRow i =
        (* subtract the already-solved rows, then divide by the diagonal *)
        let
          val (lo, hi) = if lower then (0, i) else (i + 1, n)
        in
          for (lo, hi, fn p =>
            let val tip = Array.sub (ta, i * n + p)
            in
              for (0, k, fn j =>
                Array.update (x, i * k + j,
                  Array.sub (x, i * k + j) - tip * Array.sub (x, p * k + j)))
            end);
          if unitDiag then ()
          else
            let val d = Array.sub (ta, i * n + i)
            in for (0, k, fn j =>
                 Array.update (x, i * k + j, Array.sub (x, i * k + j) / d))
            end
        end
    in
      if lower then for (0, n, solveRow) else forDown (n - 1, 0, solveRow);
      {r = n, c = k, a = x}
    end

  val solveLower     = triSolve "solveLower" (true, false)
  val solveUpper     = triSolve "solveUpper" (false, false)
  val solveLowerUnit = triSolve "solveLowerUnit" (true, true)
  val solveUpperUnit = triSolve "solveUpperUnit" (false, true)

  fun choleskySolve (l : t) (b : t) =
    let
      val n = requireSquare "choleskySolve" l
      val () =
        if rows b <> n then
          raise Dim ("choleskySolve: rhs has " ^ Int.toString (rows b) ^
                     " rows, factor size is " ^ Int.toString n)
        else ()
    in
      solveUpper (transpose l, solveLower (l, b))
    end

  (* --- Householder QR --- *)

  (* Householder triangularisation of a copy of the m x n matrix A, with
     p = min (m, n) steps and optional column pivoting. Step k maps column k
     (rows k..m-1) onto a multiple of e_k with H_k = I - beta_k v_k v_kᵀ; v_k
     is stored from row k on. The column is first divided by its largest
     entry, so the routine works at any scale. `w` ends up holding R in its
     upper trapezoid with zeros below; `perm.[j]` is the original index of
     the column now in position j. *)
  fun houseReduce (A as {r = m, c = n, ...} : t, pivoting) =
    let
      val {a = w, ...} = copyMat A
      val p = Int.min (m, n)
      val perm = Array.tabulate (n, fn j => j)
      val vs = Array.array (p, Array.fromList ([] : real list))
      val betas = Array.array (p, 0.0)
      fun colMax (j, k) =
        let fun go (i, best) =
              if i >= m then best
              else go (i + 1, Real.max (best, Real.abs (Array.sub (w, i * n + j))))
        in go (k, 0.0) end
      (* 2-norm of rows k..m-1 of column j *)
      fun colNorm (j, k) =
        let val big = colMax (j, k)
        in
          if big <= 0.0 orelse not (Real.isFinite big) then big
          else
            let fun go (i, s) =
                  if i >= m then s
                  else let val x = Array.sub (w, i * n + j) / big
                       in go (i + 1, s + x * x) end
            in big * Math.sqrt (go (k, 0.0)) end
        end
      fun swapCols (j1, j2) =
        if j1 = j2 then ()
        else
          let val t = Array.sub (perm, j1)
          in
            Array.update (perm, j1, Array.sub (perm, j2));
            Array.update (perm, j2, t);
            for (0, m, fn i =>
              let val x = Array.sub (w, i * n + j1)
              in
                Array.update (w, i * n + j1, Array.sub (w, i * n + j2));
                Array.update (w, i * n + j2, x)
              end)
          end
      fun choose k =
        let fun go (j, bj, bv) =
              if j >= n then bj
              else let val v = colNorm (j, k)
                   in if v > bv then go (j + 1, j, v) else go (j + 1, bj, bv) end
        in go (k + 1, k, colNorm (k, k)) end
      fun step k =
        let
          val () = if pivoting then swapCols (k, choose k) else ()
          val big = colMax (k, k)
        in
          (* Nothing to do for the last row, or for a column already zero. *)
          if k = m - 1 orelse big <= 0.0 then
            Array.update (vs, k, Array.array (m - k, 0.0))
          else
            let
              val v = Array.tabulate (m - k, fn i =>
                        Array.sub (w, (k + i) * n + k) / big)
              val sigma = Math.sqrt (Array.foldl (fn (x, s) => s + x * x) 0.0 v)
              val v0 = Array.sub (v, 0)
              val sg = if v0 >= 0.0 then 1.0 else ~1.0
              val beta = 1.0 / (sigma * (sigma + Real.abs v0))
              val () = Array.update (v, 0, v0 + sg * sigma)
              val () = Array.update (vs, k, v)
              val () = Array.update (betas, k, beta)
            in
              for (k + 1, n, fn j =>
                let
                  fun dot (i, s) =
                    if i >= m then s
                    else dot (i + 1, s + Array.sub (v, i - k)
                                         * Array.sub (w, i * n + j))
                  val t = beta * dot (k, 0.0)
                in
                  for (k, m, fn i =>
                    Array.update (w, i * n + j,
                      Array.sub (w, i * n + j) - t * Array.sub (v, i - k)))
                end);
              Array.update (w, k * n + k, ~ sg * sigma * big);
              for (k + 1, m, fn i => Array.update (w, i * n + k, 0.0))
            end
        end
      val () = for (0, p, step)
    in
      {m = m, n = n, p = p, w = w, vs = vs, betas = betas, perm = perm}
    end

  type house = {m : int, n : int, p : int, w : real array,
                vs : real array array, betas : real array, perm : int array}

  (* X <- H_k X for k ascending (that is Qᵀ X) or descending (Q X), where
     Q = H_0 H_1 ... H_(p-1). X has m rows. *)
  fun applyReflectors ({m, p, vs, betas, ...} : house,
                       {c = xc, a = xa, ...} : t, ascending) =
    let
      fun one k =
        let val v = Array.sub (vs, k) and beta = Array.sub (betas, k)
        in
          if Real.== (beta, 0.0) then ()
          else
            for (0, xc, fn j =>
              let
                fun dot (i, s) =
                  if i >= m then s
                  else dot (i + 1, s + Array.sub (v, i - k)
                                       * Array.sub (xa, i * xc + j))
                val t = beta * dot (k, 0.0)
              in
                for (k, m, fn i =>
                  Array.update (xa, i * xc + j,
                    Array.sub (xa, i * xc + j) - t * Array.sub (v, i - k)))
              end)
        end
    in
      if ascending then for (0, p, one) else forDown (p - 1, 0, one)
    end

  (* R's diagonal entry i is negative: Q's column i and R's row i are negated
     so that the diagonal of R comes out non-negative. *)
  fun flipped ({n, w, ...} : house, i) = Array.sub (w, i * n + i) < 0.0

  (* Q (its first qc columns) and R (its first rr rows) from a reduction. *)
  fun houseQR (h as {m, n, p, w, ...} : house, qc, rr) =
    let
      val Q as {a = qa, ...} =
        {r = m, c = qc,
         a = Array.tabulate (m * qc, fn k =>
               if k div qc = k mod qc then 1.0 else 0.0)} : t
      val () = applyReflectors (h, Q, false)
      val ra = Array.tabulate (rr * n, fn k => Array.sub (w, k))
      val () =
        for (0, p, fn i =>
          if flipped (h, i) then
            (for (0, m, fn l =>
               Array.update (qa, l * qc + i, ~ (Array.sub (qa, l * qc + i))));
             for (i, n, fn j =>
               Array.update (ra, i * n + j, ~ (Array.sub (ra, i * n + j)))))
          else ())
    in
      {q = Q, r = {r = rr, c = n, a = ra} : t}
    end

  fun qrThin (A : t) =
    let val h as {p, ...} = houseReduce (A, false) in houseQR (h, p, p) end

  fun qrFull (A : t) =
    let val h as {m, ...} = houseReduce (A, false) in houseQR (h, m, m) end

  fun qrApplyT (A : t) (B : t) =
    let
      val h as {m, p, ...} = houseReduce (A, false)
      val () =
        if rows B <> m then
          raise Dim ("qrApplyT: " ^ Int.toString (rows B) ^ " rows, expected "
                     ^ Int.toString m)
        else ()
      val X as {c = xc, a = xa, ...} = copyMat B
    in
      applyReflectors (h, X, true);
      for (0, p, fn i =>
        if flipped (h, i) then
          for (0, xc, fn j =>
            Array.update (xa, i * xc + j, ~ (Array.sub (xa, i * xc + j))))
        else ());
      X
    end

  fun qrPivot (A : t) =
    let
      val h as {m, n, p, w, perm, ...} = houseReduce (A, true)
      val {q, r} = houseQR (h, p, p)
      val top = Real.abs (Array.sub (w, 0))
      (* (max * eps) first: top * max could overflow *)
      val tol = top * (Real.fromInt (Int.max (m, n)) * eps)
      fun count (i, acc) =
        if i >= p then acc
        else count (i + 1, if Real.abs (Array.sub (w, i * n + i)) > tol
                           then acc + 1 else acc)
    in
      {q = q, r = r, perm = Array.vector perm, rank = count (0, 0)}
    end

  fun orthonormalize (A : t) = #q (qrThin A)

  (* --- more from the SVD --- *)

  fun svdValues (A : t) =
    let
      val (As, k) = rescale A
      val W = if rows As >= cols As then copyMat As else transpose As
      val m = rows W and n = cols W
      val () = jacobiOrthogonalise (W, m, n, NONE)
      val sRaw = Array.tabulate (n, fn j => Math.sqrt (colDot (W, m, j, j)))
      val order = sortIndices (n, fn (i, j) =>
                    Array.sub (sRaw, i) > Array.sub (sRaw, j))
    in
      Vector.fromList (List.map (fn i => ldexp (Array.sub (sRaw, i), k)) order)
    end

  (* `svd` of the rescaled matrix: A = u * diag (s * 2^k) * vt. For entries
     in the ordinary range k = 0 and this is `svd A` itself. *)
  fun svdScaled (A : t) =
    let val (As, k) = rescale A
        val {u, s, vt} = svd As
    in {u = u, s = s, vt = vt, k = k} end

  (* Number of leading singular values that count as non-zero. *)
  fun countAbove (s : real array, tol) =
    let val k = Array.length s
        fun go (i, acc) =
          if i >= k then acc
          else go (i + 1, if Array.sub (s, i) > tol andalso Array.sub (s, i) > 0.0
                          then acc + 1 else acc)
    in go (0, 0) end

  fun relTol (rtol, s : real array) = rtol * Array.sub (s, 0)

  fun rankWith rtol (A : t) =
    let val {s, ...} = svdScaled A in countAbove (s, relTol (rtol, s)) end

  (* V diag(1/s_i) Uᵀ over the singular values above tol. *)
  fun pinvFrom ({u, s, vt} : {u : t, s : real array, vt : t}, n, m, tol) =
    let
      val P as {a = pa, ...} = zeros (n, m)
      val k = Array.length s
    in
      for (0, k, fn i =>
        let val si = Array.sub (s, i)
        in
          if si > tol andalso si > 0.0 then
            let val w = 1.0 / si
            in
              for (0, n, fn j =>
                for (0, m, fn l =>
                  Array.update (pa, j * m + l,
                    Array.sub (pa, j * m + l) + w * sub (vt, i, j) * sub (u, l, i))))
            end
          else ()
        end);
      P
    end

  (* pinv (As * 2^k) = pinv As * 2^~k *)
  fun unscalePinv (P : t, k) = if k = 0 then P else mapMat (fn x => ldexp (x, ~ k)) P

  fun pinvWith rtol (A : t) =
    let val {u, s, vt, k} = svdScaled A
    in
      unscalePinv (pinvFrom ({u = u, s = s, vt = vt}, cols A, rows A,
                             relTol (rtol, s)), k)
    end

  (* Extend the m x k matrix U (orthonormal columns, k <= m) to m x m. *)
  fun completeBasis ({r = m, c = k, a = ua} : t) : t =
    let
      val F as {a = fa, ...} = zeros (m, m)
    in
      for (0, m * k, fn i =>
        Array.update (fa, (i div k) * m + i mod k, Array.sub (ua, i)));
      for (k, m, fn j => completeColumn (F, m, j));
      F
    end

  (* svdFull with the singular values still scaled by 2^~k. *)
  fun svdFullScaled (A : t) =
    let
      val m = rows A and n = cols A
      val {u, s, vt, k} = svdScaled A
    in
      {u = if m > n then completeBasis u else u,
       s = s,
       vt = if n > m then transpose (completeBasis (transpose vt)) else vt,
       k = k}
    end

  fun svdFull (A : t) =
    let val {u, s, vt, k} = svdFullScaled A
    in {u = u, s = Vector.tabulate (Array.length s, fn i => ldexp (Array.sub (s, i), k)),
        vt = vt}
    end

  (* The rank decisions below compare the scaled singular values with each
     other, so they do not depend on k. *)
  fun rangeOf (A : t) =
    let
      val {u, s, ...} = svdScaled A
      val rk = countAbove (s, svTol (A, s))
    in
      List.tabulate (rk, fn j => col (u, j))
    end

  fun nullSpace (A : t) =
    let
      val {s, vt, ...} = svdFullScaled A
      val rk = countAbove (s, svTol (A, s))
    in
      List.tabulate (cols A - rk, fn j => row (vt, rk + j))
    end

  fun projector (A : t) =
    let
      val m = rows A
      val P as {a = pa, ...} = zeros (m, m)
    in
      List.app
        (fn u =>
           for (0, m * m, fn k =>
             Array.update (pa, k, Array.sub (pa, k)
                                  + Vector.sub (u, k div m) * Vector.sub (u, k mod m))))
        (rangeOf A);
      P
    end

  fun lstsqMinNorm (A : t) b =
    let
      val m = rows A and n = cols A
      val () =
        if List.length b <> m then
          raise Dim ("lstsqMinNorm: rhs length " ^ Int.toString (List.length b)
                     ^ " <> rows " ^ Int.toString m)
        else ()
      val bv = Vector.fromList b
      val {u, s, vt, k} = svdScaled A
      val tol = svTol (A, s)
      val x = Vector.map (fn v => ldexp (v, ~ k))
                (mulVec (pinvFrom ({u = u, s = s, vt = vt}, n, m, tol), bv))
      val res = Vec.axpy (~1.0, bv, mulVec (A, x))
    in
      {x = Vector.foldr (op ::) [] x, rank = countAbove (s, tol),
       residual = Vec.norm2 res}
    end

  (* --- eigenvalues of a general (non-symmetric) matrix --- *)

  exception NoConvergence

  (* Parlett-Reinsch scaling by powers of two (no permutation): repeatedly
     pick f so that row i and column i of D⁻¹ A D have comparable 1-norms. *)
  fun balance (A : t) =
    let
      val n = requireSquare "balance" A
      val B as {a = b, ...} = copyMat A
      val d = Array.array (n, 1.0)
      fun offSums i =
        let fun go (j, c, r) =
              if j >= n then (c, r)
              else if j = i then go (j + 1, c, r)
              else go (j + 1, c + Real.abs (Array.sub (b, j * n + i)),
                       r + Real.abs (Array.sub (b, i * n + j)))
        in go (0, 0.0, 0.0) end
      fun visit (i, changed) =
        if i >= n then changed
        else
          let val (c, r) = offSums i
          in
            if c > 0.0 andalso r > 0.0
               andalso Real.isFinite c andalso Real.isFinite r
            then
              let
                (* the bounds on f keep it a finite power of two *)
                fun up (f, c) =
                  if c < r / 2.0 andalso f < 1E150 then up (f * 2.0, c * 4.0)
                  else (f, c)
                fun down (f, c) =
                  if c > r * 2.0 andalso f > 1E~150 then down (f / 2.0, c / 4.0)
                  else (f, c)
                val (f, c') = down (up (1.0, c))
              in
                if (c' + r) / f < 0.95 * (c + r) then
                  (Array.update (d, i, Array.sub (d, i) * f);
                   for (0, n, fn j =>
                     Array.update (b, i * n + j, Array.sub (b, i * n + j) / f));
                   for (0, n, fn j =>
                     Array.update (b, j * n + i, Array.sub (b, j * n + i) * f));
                   visit (i + 1, true))
                else visit (i + 1, changed)
              end
            else visit (i + 1, changed)
          end
      fun loop k = if k >= 100 then () else if visit (0, false) then loop (k + 1) else ()
    in
      loop 0; {b = B, scale = Array.vector d}
    end

  (* Householder reduction to upper Hessenberg form: A = Q H Qᵀ. *)
  fun hessenbergArrays (A : t) =
    let
      val n = rows A
      val {a = h, ...} = copyMat A
      val {a = q, ...} = identity n
      fun step k =
        let
          fun colMax (i, best) =
            if i >= n then best
            else colMax (i + 1, Real.max (best, Real.abs (Array.sub (h, i * n + k))))
        in
          (* Column k is already in Hessenberg form: leave it untouched. *)
          if colMax (k + 2, 0.0) <= 0.0 then ()
          else
            let
              val big = colMax (k + 1, 0.0)
              val len = n - k - 1
              val v = Array.tabulate (len, fn i =>
                        Array.sub (h, (k + 1 + i) * n + k) / big)
              val sigma = Math.sqrt (Array.foldl (fn (x, s) => s + x * x) 0.0 v)
              val v0 = Array.sub (v, 0)
              val sg = if v0 >= 0.0 then 1.0 else ~1.0
              val beta = 1.0 / (sigma * (sigma + Real.abs v0))
              val () = Array.update (v, 0, v0 + sg * sigma)
              (* X <- X H on columns k+1..n-1, for every row *)
              fun right x =
                for (0, n, fn i =>
                  let
                    fun dot (j, s) =
                      if j >= len then s
                      else dot (j + 1, s + Array.sub (x, i * n + k + 1 + j)
                                           * Array.sub (v, j))
                    val t = beta * dot (0, 0.0)
                  in
                    for (0, len, fn j =>
                      Array.update (x, i * n + k + 1 + j,
                        Array.sub (x, i * n + k + 1 + j) - t * Array.sub (v, j)))
                  end)
            in
              (* H <- H_k H on rows k+1..n-1, columns k+1..n-1 *)
              for (k + 1, n, fn j =>
                let
                  fun dot (i, s) =
                    if i >= len then s
                    else dot (i + 1, s + Array.sub (v, i)
                                         * Array.sub (h, (k + 1 + i) * n + j))
                  val t = beta * dot (0, 0.0)
                in
                  for (0, len, fn i =>
                    Array.update (h, (k + 1 + i) * n + j,
                      Array.sub (h, (k + 1 + i) * n + j) - t * Array.sub (v, i)))
                end);
              (* column k itself: becomes (alpha, 0, ..., 0) below row k *)
              Array.update (h, (k + 1) * n + k, ~ sg * sigma * big);
              for (k + 2, n, fn i => Array.update (h, i * n + k, 0.0));
              right h;
              right q
            end
        end
    in
      for (0, n - 2, step); (n, h, q)
    end

  fun hessenberg (A : t) =
    let
      val _ = requireSquare "hessenberg" A
      val (n, h, q) = hessenbergArrays A
    in
      {h = {r = n, c = n, a = h} : t, q = {r = n, c = n, a = q} : t}
    end

  (* Francis implicit double-shift QR on the n x n upper Hessenberg array h,
     in place, after EISPACK hqr2: on return h is quasi upper-triangular
     (real Schur form) and, when z is given, the same orthogonal similarity
     has been applied to z from the right. A negligible subdiagonal entry is
     set to zero when found. An exceptional shift is taken every tenth
     iteration on one block (10, 20, 30, ...), alternating between the two
     kinds: taking them only once lets some matrices stall. More than 30 * n
     iterations in all raise NoConvergence. The entries must be of moderate
     size (callers rescale): products of two entries are formed unscaled. *)
  fun francis (n, h : real array, z : real array option) =
    let
      fun H (i, j) = Array.sub (h, i * n + j)
      fun setH (i, j, x) = Array.update (h, i * n + j, x)
      fun eachZ f = case z of SOME za => f za | NONE => ()
      val norm =
        let fun go (i, j, s) =
              if i >= n then s
              else if j >= n then go (i + 1, Int.max (i, 0), s)
              else go (i, j + 1, s + Real.abs (H (i, j)))
        in go (0, 0, 0.0) end
      val exshift = ref 0.0
      val total = ref 0
      val limit = 30 * n

      (* One double QR step on the active block l..en. *)
      fun qrStep (l, en, iter) =
        let
          val x = ref (H (en, en))
          val y = ref (H (en - 1, en - 1))
          val w = ref (H (en, en - 1) * H (en - 1, en))
          val p = ref 0.0 and q = ref 0.0 and r = ref 0.0
          val s = ref 0.0 and zz = ref 0.0
          val () =
            if iter mod 20 = 10 then
              (* Wilkinson's original ad hoc shift *)
              (exshift := !exshift + !x;
               for (0, en + 1, fn i => setH (i, i, H (i, i) - !x));
               s := Real.abs (H (en, en - 1)) + Real.abs (H (en - 1, en - 2));
               x := 0.75 * !s; y := !x; w := ~0.4375 * !s * !s)
            else ()
          val () =
            if iter > 0 andalso iter mod 20 = 0 then
              (* MATLAB's ad hoc shift *)
              (s := (!y - !x) / 2.0;
               s := !s * !s + !w;
               if !s > 0.0 then
                 (s := Math.sqrt (!s);
                  if !y < !x then s := ~ (!s) else ();
                  s := !x - !w / ((!y - !x) / 2.0 + !s);
                  for (0, en + 1, fn i => setH (i, i, H (i, i) - !s));
                  exshift := !exshift + !s;
                  x := 0.964; y := 0.964; w := 0.964)
               else ())
            else ()
          (* Look for two consecutive small subdiagonal entries. *)
          fun findM m =
            let
              val () = zz := H (m, m)
              val () = r := !x - !zz
              val () = s := !y - !zz
              val () = p := (!r * !s - !w) / H (m + 1, m) + H (m, m + 1)
              val () = q := H (m + 1, m + 1) - !zz - !r - !s
              val () = r := H (m + 2, m + 1)
              val () = s := Real.abs (!p) + Real.abs (!q) + Real.abs (!r)
              val () =
                if !s > 0.0 then (p := !p / !s; q := !q / !s; r := !r / !s)
                else ()
            in
              if m = l then m
              else if Real.abs (H (m, m - 1)) * (Real.abs (!q) + Real.abs (!r))
                      < macheps * (Real.abs (!p)
                                   * (Real.abs (H (m - 1, m - 1)) + Real.abs (!zz)
                                      + Real.abs (H (m + 1, m + 1))))
              then m
              else findM (m - 1)
            end
          val m = findM (en - 2)
          val () =
            for (m + 2, en + 1, fn i =>
              (setH (i, i - 2, 0.0);
               if i > m + 2 then setH (i, i - 3, 0.0) else ()))
          fun chase k =
            if k > en - 1 then ()
            else
              let
                val notlast = k <> en - 1
                val skip =
                  if k <> m then
                    (p := H (k, k - 1);
                     q := H (k + 1, k - 1);
                     r := (if notlast then H (k + 2, k - 1) else 0.0);
                     x := Real.abs (!p) + Real.abs (!q) + Real.abs (!r);
                     if Real.== (!x, 0.0) then true
                     else (p := !p / !x; q := !q / !x; r := !r / !x; false))
                  else false
              in
                if skip then chase (k + 1)
                else
                  let
                    val () = s := Math.sqrt (!p * !p + !q * !q + !r * !r)
                    val () = if !p < 0.0 then s := ~ (!s) else ()
                  in
                    if Real.== (!s, 0.0) then chase (k + 1)
                    else
                      let
                        val () =
                          if k <> m then setH (k, k - 1, ~ (!s) * !x)
                          else if l <> m then setH (k, k - 1, ~ (H (k, k - 1)))
                          else ()
                        val () = p := !p + !s
                        val () = x := !p / !s
                        val () = y := !q / !s
                        val () = zz := !r / !s
                        val () = q := !q / !p
                        val () = r := !r / !p
                        val (x, y, zz, q, r) = (!x, !y, !zz, !q, !r)
                        (* row modification *)
                        val () =
                          for (k, n, fn j =>
                            let
                              val t0 = H (k, j) + q * H (k + 1, j)
                              val t =
                                if notlast then
                                  let val t1 = t0 + r * H (k + 2, j)
                                  in setH (k + 2, j, H (k + 2, j) - t1 * zz); t1 end
                                else t0
                            in
                              setH (k, j, H (k, j) - t * x);
                              setH (k + 1, j, H (k + 1, j) - t * y)
                            end)
                        (* column modification, on h and on z *)
                        fun columns (a, hi) =
                          for (0, hi, fn i =>
                            let
                              val ik = i * n + k
                              val t0 = x * Array.sub (a, ik) + y * Array.sub (a, ik + 1)
                              val t =
                                if notlast then
                                  let val t1 = t0 + zz * Array.sub (a, ik + 2)
                                  in
                                    Array.update (a, ik + 2,
                                      Array.sub (a, ik + 2) - t1 * r);
                                    t1
                                  end
                                else t0
                            in
                              Array.update (a, ik, Array.sub (a, ik) - t);
                              Array.update (a, ik + 1, Array.sub (a, ik + 1) - t * q)
                            end)
                        val () = columns (h, Int.min (en, k + 3) + 1)
                        val () = eachZ (fn za => columns (za, n))
                      in
                        chase (k + 1)
                      end
                  end
              end
        in
          chase m
        end

      (* The trailing 2 x 2 block en-1..en has split off. A real pair is
         rotated to upper-triangular form; a complex pair is left alone. *)
      fun twoRoots en =
        let
          val w = H (en, en - 1) * H (en - 1, en)
          val p = (H (en - 1, en - 1) - H (en, en)) / 2.0
          val q = p * p + w
          val () = setH (en, en, H (en, en) + !exshift)
          val () = setH (en - 1, en - 1, H (en - 1, en - 1) + !exshift)
        in
          if q >= 0.0 then
            let
              val root = Math.sqrt (Real.abs q)
              val zz = if p >= 0.0 then p + root else p - root
              val x = H (en, en - 1)
              val s = Real.abs x + Real.abs zz
              val p1 = x / s and q1 = zz / s
              val r = Math.sqrt (p1 * p1 + q1 * q1)
              val p = p1 / r and q = q1 / r
              fun columns (a, hi) =
                for (0, hi, fn i =>
                  let
                    val i0 = i * n + en - 1
                    val t = Array.sub (a, i0)
                  in
                    Array.update (a, i0, q * t + p * Array.sub (a, i0 + 1));
                    Array.update (a, i0 + 1, q * Array.sub (a, i0 + 1) - p * t)
                  end)
            in
              for (en - 1, n, fn j =>
                let val t = H (en - 1, j)
                in
                  setH (en - 1, j, q * t + p * H (en, j));
                  setH (en, j, q * H (en, j) - p * t)
                end);
              columns (h, en + 1);
              eachZ (fn za => columns (za, n));
              setH (en, en - 1, 0.0)
            end
          else ()
        end

      fun deflate (en, iter) =
        if en < 0 then ()
        else
          let
            fun findL l =
              if l <= 0 then 0
              else
                let
                  val s0 = Real.abs (H (l - 1, l - 1)) + Real.abs (H (l, l))
                  val s = if Real.== (s0, 0.0) then norm else s0
                in
                  if Real.abs (H (l, l - 1)) <= macheps * s
                  then (setH (l, l - 1, 0.0); l)
                  else findL (l - 1)
                end
            val l = findL en
          in
            if l = en then
              (setH (en, en, H (en, en) + !exshift); deflate (en - 1, 0))
            else if l = en - 1 then (twoRoots en; deflate (en - 2, 0))
            else if !total >= limit then raise NoConvergence
            else (total := !total + 1; qrStep (l, en, iter); deflate (en, iter + 1))
          end
      val () = deflate (n - 1, 0)
    in
      (* Entries below the subdiagonal are zero in exact arithmetic; the
         sweeps leave stale values there. *)
      for (2, n, fn i => for (0, i - 1, fn j => setH (i, j, 0.0)))
    end

  fun schur (A : t) =
    let
      val _ = requireSquare "schur" A
      val (As, k) = rescale A
      val (n, h, q) = hessenbergArrays As
      val () = francis (n, h, SOME q)
      val () = if k = 0 then () else Array.modify (fn x => ldexp (x, k)) h
    in
      {t = {r = n, c = n, a = h} : t, z = {r = n, c = n, a = q} : t}
    end

  (* sqrt (x^2 + y^2) without overflow *)
  fun hypot (x, y) =
    let val ax = Real.abs x and ay = Real.abs y
        val big = Real.max (ax, ay) and small = Real.min (ax, ay)
    in
      if Real.== (big, 0.0) then 0.0
      else let val t = small / big in big * Math.sqrt (1.0 + t * t) end
    end

  (* Eigenvalues of a real Schur form, block by block down the diagonal. *)
  fun schurEigenvalues (n, h : real array) =
    let
      fun H (i, j) = Array.sub (h, i * n + j)
      fun go (i, acc) =
        if i >= n then List.rev acc
        else if i = n - 1 orelse Real.== (H (i + 1, i), 0.0) then
          go (i + 1, (H (i, i), 0.0) :: acc)
        else
          let
            val a = H (i, i) and b = H (i, i + 1)
            val c = H (i + 1, i) and d = H (i + 1, i + 1)
            val p = (a - d) / 2.0
            val q = p * p + b * c
          in
            if q >= 0.0 then
              let
                val root = Math.sqrt q
                val zz = if p >= 0.0 then p + root else p - root
                val l1 = d + zz
                val l2 = if Real.== (zz, 0.0) then l1 else d - b * c / zz
              in
                go (i + 2, (l2, 0.0) :: (l1, 0.0) :: acc)
              end
            else
              let val im = Math.sqrt (~ q)
              in go (i + 2, (d + p, ~ im) :: (d + p, im) :: acc) end
          end
    in
      go (0, [])
    end

  fun eigvals (A : t) =
    let
      val _ = requireSquare "eigvals" A
      val (As, k) = rescale A
      val (n, h, _) = hessenbergArrays (#b (balance As))
      val () = francis (n, h, NONE)
      val ev = Array.fromList (schurEigenvalues (n, h))
      fun precedes (i, j) =
        let
          val (ri, ii) = Array.sub (ev, i) and (rj, ij) = Array.sub (ev, j)
          val mi = hypot (ri, ii) and mj = hypot (rj, ij)
        in
          mi > mj orelse
          (Real.== (mi, mj) andalso
           (ri > rj orelse (Real.== (ri, rj) andalso ii > ij)))
        end
    in
      (* ordered while still scaled, so that no modulus overflows *)
      Vector.fromList
        (List.map (fn i => let val (re, im) = Array.sub (ev, i)
                           in (ldexp (re, k), ldexp (im, k)) end)
           (sortIndices (n, precedes)))
    end

  (* --- text --- *)

  (* The correctly rounded double nearest to digits * 10^e10, where `digits`
     is a string of decimal digits. Exact integer arithmetic throughout, so
     the result does not depend on the compiler's own Real.fromString (which
     is not correctly rounded everywhere). *)
  local
    val two = IntInf.fromInt 2
    val ten = IntInf.fromInt 10
    val zero = IntInf.fromInt 0
    val chunk = IntInf.pow (two, 27)
    fun bitLen (x : IntInf.int) =
      let fun go (x, acc) =
            if x >= chunk then go (x div chunk, acc + 27)
            else if x > zero then go (x div two, acc + 1)
            else acc
      in go (x, 0) end
    (* exact for x <= 2^54 *)
    fun smallToReal (x : IntInf.int) =
      Real.fromInt (IntInf.toInt (x div chunk)) * 134217728.0
      + Real.fromInt (IntInf.toInt (x mod chunk))
    fun scale2 (x : real, k) =
      if k > 0 then scale2 (x * 2.0, k - 1)
      else if k < 0 then scale2 (x * 0.5, k + 1)
      else x
    fun pow10 k = if k <= 0 then 1.0 else 10.0 * pow10 (k - 1)
    fun digitsToInt s =
      CharVector.foldl
        (fn (ch, acc) => acc * ten + IntInf.fromInt (Char.ord ch - 48)) zero s
  in
    fun decimalToReal (digits : string, e10 : int) : real =
      let
        (* drop leading zeros, and trailing ones into the exponent *)
        val ds = Substring.dropl (fn ch => ch = #"0") (Substring.full digits)
        val trimmed = Substring.dropr (fn ch => ch = #"0") ds
        val e10 = e10 + (Substring.size ds - Substring.size trimmed)
        val nd = Substring.size trimmed
      in
        if nd = 0 then 0.0
        else if e10 + nd > 310 then Real.posInf
        else if e10 + nd < ~330 then 0.0
        else
          let val m = digitsToInt (Substring.string trimmed)
          in
            if nd <= 15 andalso e10 >= ~22 andalso e10 <= 22 then
              (* both operands are exact, so one rounding *)
              if e10 >= 0 then smallToReal m * pow10 e10
              else smallToReal m / pow10 (~ e10)
            else
              let
                val (num, den) =
                  if e10 >= 0 then (m * IntInf.pow (ten, e10), IntInf.fromInt 1)
                  else (m, IntInf.pow (ten, ~ e10))
                (* shift so that the quotient has about 64 bits *)
                val sh = 64 - (bitLen num - bitLen den)
                val num' = if sh > 0 then num * IntInf.pow (two, sh) else num
                val den' = if sh < 0 then den * IntInf.pow (two, ~ sh) else den
                val q = num' div den'
                val sticky = num' mod den' <> zero
                val nb = bitLen q
                val e2 = nb - 1 - sh          (* value is in [2^e2, 2^(e2+1)) *)
                (* mantissa bits available: 53, fewer for subnormals *)
                val keep = if e2 >= ~1022 then 53 else e2 + 1075
              in
                if keep < 0 then 0.0
                else
                  let
                    val drop = nb - keep
                    val unit = IntInf.pow (two, drop)
                    val top = q div unit
                    val low = q mod unit
                    val half = unit div two
                    val up = low > half
                             orelse (low = half
                                     andalso (sticky orelse top mod two <> zero))
                    val top' = if up then top + IntInf.fromInt 1 else top
                  in
                    scale2 (smallToReal top', drop - sh)
                  end
              end
          end
      end

    (* x = mant * 2^ex exactly, with 2^52 <= mant < 2^53 (x > 0, finite).
       Doubling and halving are exact, subnormals included. *)
    fun decompose (x : real) =
      let
        val two52 = 4503599627370496.0
        fun up (y, e) = if y < two52 then up (y * 2.0, e - 1) else (y, e)
        fun down (y, e) = if y >= two52 * 2.0 then down (y * 0.5, e + 1) else (y, e)
        val (y, e) = down (up (x, 0))
        val hi = Real.floor (y / 134217728.0)
        val lo = Real.floor (y - Real.fromInt hi * 134217728.0)
      in
        (IntInf.fromInt hi * chunk + IntInf.fromInt lo, e)
      end

    fun shortestDigitsExact (x : real) =
      let
        val one = IntInf.fromInt 1
        val (mant, ex) = decompose x
        (* x = num / den *)
        val (num, den) = if ex >= 0 then (mant * IntInf.pow (two, ex), one)
                         else (mant, IntInf.pow (two, ~ ex))
        fun pow10i k = IntInf.pow (ten, k)
        (* is 10^k <= x ? *)
        fun atLeast k = if k >= 0 then num >= den * pow10i k
                        else num * pow10i (~ k) >= den
        (* k with 10^k <= x < 10^(k+1), from an estimate off by a few at most *)
        fun settle k = if not (atLeast k) then settle (k - 1)
                       else if atLeast (k + 1) then settle (k + 1)
                       else k
        val k = settle (((bitLen num - bitLen den) * 30103) div 100000)
        fun readsBack (q, e, p) =
          Real.== (decimalToReal (IntInf.toString q, e - (p - 1)), x)
        (* The two p-digit decimals around x, nearer one first, each as an
           integer of p digits with its decimal exponent. Just below a power
           of two the doubles above x are twice as far away as those below,
           so the farther decimal can read back as x when the nearer one does
           not; both are tried. *)
        fun candidates p =
          let
            val shift = p - 1 - k
            val (n', d') = if shift >= 0 then (num * pow10i shift, den)
                           else (num, den * pow10i (~ shift))
            val lo = n' div d'
            val twice = two * (n' mod d')
            (* 9.99.. can round up to the next power of ten *)
            fun norm q = if q >= pow10i p then (q div ten, k + 1) else (q, k)
            val below = norm lo and above = norm (lo + one)
          in
            if twice > d' orelse (twice = d' andalso lo mod two <> zero)
            then [above, below] else [below, above]
          end
        fun try p =
          let val cs = candidates p
          in
            case List.find (fn (q, e) => readsBack (q, e, p)) cs of
              SOME (q, e) => (IntInf.toString q, e)
            | NONE => if p >= 17 then let val (q, e) = hd cs in (IntInf.toString q, e) end
                      else try (p + 1)
          end
        val (digits, e) = try 1
        val trimmed = Substring.string
                        (Substring.dropr (fn ch => ch = #"0") (Substring.full digits))
      in
        (trimmed, e)
      end
  end

  (* Decimal digits that read back as exactly x (x > 0, finite): the digit
     string d1 d2 ... dp without trailing zeros and the exponent e with
     x = d1.d2...dp * 10^e, for the smallest p that allows it (and, for that
     p, the decimal nearest to x). Exact integer arithmetic; 17 digits always
     suffice. *)
  fun shortestDigits (x : real) = shortestDigitsExact x

  fun zerosStr k = CharVector.tabulate (Int.max (k, 0), fn _ => #"0")

  fun realToString (x : real) =
    if Real.isNan x then "nan"
    else if Real.== (x, 0.0) then (if Real.signBit x then "-0" else "0")
    else if x < 0.0 then "-" ^ realToString (~ x)
    else if not (Real.isFinite x) then "inf"
    else
      let
        val (ds, e) = shortestDigits x
        val p = size ds
      in
        if e >= 0 andalso e <= 20 then
          if p <= e + 1 then ds ^ zerosStr (e + 1 - p)
          else String.substring (ds, 0, e + 1) ^ "." ^ String.extract (ds, e + 1, NONE)
        else if e < 0 andalso e >= ~7 then "0." ^ zerosStr (~ e - 1) ^ ds
        else
          String.substring (ds, 0, 1)
          ^ (if p > 1 then "." ^ String.extract (ds, 1, NONE) else "")
          ^ "E" ^ (if e < 0 then "-" ^ Int.toString (~ e) else Int.toString e)
      end

  (* Real.fmt with this library's sign rules: "-" for negative, no sign on a
     value that prints as zero, and "nan", "inf", "-inf". *)
  fun fmtReal rf (x : real) =
    if Real.isNan x then "nan"
    else if not (Real.isFinite x) then (if x < 0.0 then "-inf" else "inf")
    else
      let
        (* the only "~" left is the exponent's *)
        val s = String.translate (fn #"~" => "-" | ch => String.str ch)
                  (Real.fmt rf (Real.abs x))
        val mantissa = Substring.takel (fn ch => ch <> #"E") (Substring.full s)
        val nonzero =
          List.exists (fn ch => ch >= #"1" andalso ch <= #"9")
            (Substring.explode mantissa)
      in
        if x < 0.0 andalso nonzero then "-" ^ s else s
      end

  fun fmtWith f ({r, c, a} : t) =
    String.concatWith "\n"
      (List.tabulate (r, fn i =>
         String.concatWith " "
           (List.tabulate (c, fn j => f (Array.sub (a, i * c + j))))))

  fun fmt rf m = fmtWith (fmtReal rf) m
  fun toString m = fmtWith realToString m

  (* One number of the text form: [sign] digits [. digits] [E [sign] digits],
     or [sign] inf, or nan. Sign is "-", "~" or "+"; the exponent marker may
     be "e". NONE unless the whole token matches. *)
  fun parseNumber (tok : string) : real option =
    let
      val n = size tok
      fun ch i = String.sub (tok, i)
      fun isSign c = c = #"-" orelse c = #"~" orelse c = #"+"
      fun isNeg c = c = #"-" orelse c = #"~"
      val (negative, start) =
        if n > 0 andalso isSign (ch 0) then (isNeg (ch 0), 1) else (false, 0)
      fun signed x = if negative then ~ x else x
      fun digitsFrom i = if i < n andalso Char.isDigit (ch i) then digitsFrom (i + 1) else i
      val body = String.extract (tok, start, NONE)
    in
      if body = "inf" then SOME (signed Real.posInf)
      else if tok = "nan" then SOME (0.0 / 0.0)
      else
        let
          val intEnd = digitsFrom start
        in
          if intEnd = start then NONE
          else
            let
              val fracEnd =
                if intEnd < n andalso ch intEnd = #"." then digitsFrom (intEnd + 1)
                else intEnd
              val hasFrac = fracEnd > intEnd
            in
              if hasFrac andalso fracEnd = intEnd + 1 then NONE   (* "1." *)
              else
                let
                  val digits =
                    String.substring (tok, start, intEnd - start)
                    ^ (if hasFrac
                       then String.substring (tok, intEnd + 1, fracEnd - intEnd - 1)
                       else "")
                  val fracLen = if hasFrac then fracEnd - intEnd - 1 else 0
                  (* exponent: clamp far outside the double range, so that
                     no int arithmetic can overflow *)
                  fun expValue (i, acc) =
                    if i >= n then acc
                    else expValue (i + 1,
                           Int.min (100000, acc * 10 + (Char.ord (ch i) - 48)))
                  val expo =
                    if fracEnd = n then SOME 0
                    else if ch fracEnd = #"E" orelse ch fracEnd = #"e" then
                      let
                        val (eneg, es) =
                          if fracEnd + 1 < n andalso isSign (ch (fracEnd + 1))
                          then (isNeg (ch (fracEnd + 1)), fracEnd + 2)
                          else (false, fracEnd + 1)
                      in
                        if es < n andalso digitsFrom es = n then
                          SOME (if eneg then ~ (expValue (es, 0)) else expValue (es, 0))
                        else NONE
                      end
                    else NONE
                in
                  case expo of
                    NONE => NONE
                  | SOME e =>
                      if size digits > 100000 then NONE
                      else SOME (signed (decimalToReal (digits, e - fracLen)))
                end
            end
        end
    end

  fun isBlank c = c = #" " orelse c = #"\t" orelse c = #"\r"

  (* Rows are lines; entries are separated by blanks. Reading stops at the end
     of the stream or in front of a line holding no entry. *)
  fun scan getc strm =
    let
      (* the characters of the next line, and the stream after its newline *)
      fun line (s, acc) =
        case getc s of
          NONE => (String.implode (List.rev acc), s)
        | SOME (#"\n", s') => (String.implode (List.rev acc), s')
        | SOME (c, s') => line (s', c :: acc)
      fun numbers text =
        let
          val toks = String.tokens isBlank text
          fun go ([], acc) = SOME (List.rev acc)
            | go (t :: ts, acc) =
                (case parseNumber t of
                   NONE => NONE
                 | SOME x => go (ts, x :: acc))
        in
          go (toks, [])
        end
      fun finish (rowsRev, s) =
        case rowsRev of
          [] => NONE
        | _ => SOME (fromRows (List.rev rowsRev), s)
      fun loop (s, width, rowsRev) =
        case getc s of
          NONE => finish (rowsRev, s)
        | SOME _ =>
            let val (text, s') = line (s, [])
            in
              case numbers text of
                NONE => NONE
              | SOME [] => finish (rowsRev, s)
              | SOME xs =>
                  if width >= 0 andalso List.length xs <> width then NONE
                  else loop (s', List.length xs, xs :: rowsRev)
            end
    in
      loop (strm, ~1, [])
    end

  fun fromString s =
    case scan Substring.getc (Substring.full s) of
      SOME (m, rest) => if Substring.isEmpty rest then SOME m else NONE
    | NONE => NONE

  (* --- names that shadow earlier bindings, bound last --- *)

  val map = mapMat
  val foldl = foldlMat
  val app = appMat
  val range = rangeOf
end
