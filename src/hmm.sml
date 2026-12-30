(* hmm.sml

   Hidden Markov Models in pure Standard ML. See hmm.sig for the contract.

   The transition matrix A and emission matrix B are held as dense
   `Matrix.t` values from the vendored `sml-matrix` (A is numStates x numStates,
   B is numStates x numObs); the initial distribution pi is a `real array`.
   Storing A and B in the matrix type keeps all the model's linear algebra in
   one well-tested place and is what distinguishes the implementation from the
   plain Markov-chain library.

   `forward`, `backward` and Baum-Welch multiply and add probabilities in the
   small extended-range type `xreal` below, so nothing underflows, however long
   the sequence. `forward` and Baum-Welch also renormalise each column of
   probabilities to sum to 1 (the *scaled* recursion). Viterbi runs in
   log-space. *)

structure Hmm :> HMM =
struct
  exception Hmm of string

  structure M = Matrix

  (* A model: counts, pi, and A/B held as matrices. *)
  type t = { ns : int
           , no : int
           , pi : real array
           , a  : M.t      (* ns x ns *)
           , b  : M.t }    (* ns x no *)

  val tol = 1E~9

  (* --- small helpers --- *)

  fun sumList xs = List.foldl (fn (x, acc) => x + acc) 0.0 xs

  (* NaN fails every comparison, so it is tested for by name. *)
  fun checkDist what xs =
    let
      val () =
        List.app
          (fn x => if Real.isNan x then raise Hmm (what ^ ": probability is NaN")
                   else if x < ~tol then raise Hmm (what ^ ": negative probability")
                   else ())
          xs
      val s = sumList xs
    in
      if Real.abs (s - 1.0) > 1E~6 then
        raise Hmm (what ^ ": distribution does not sum to 1")
      else ()
    end

  (* ln, with ln 0 = -inf. *)
  fun safeLn x = if x <= 0.0 then Real.negInf else Math.ln x

  (* --- reals that cannot underflow ---

     (r, k) stands for r * 2^(512 k), where r is 0 or 2^~256 <= |r| < 2^256.
     Scaling by a power of 2 is exact, so each operation rounds exactly as the
     same operation on `real` does whenever that one stays in range. A plain
     real is not enough even when columns are renormalised: a state that is
     hopeless now can be the one that explains the symbols still to come. *)
  type xreal = real * int

  val up256 = Real.fromManExp { man = 1.0, exp = 256 }
  val down256 = 1.0 / up256
  val up512 = up256 * up256
  val down512 = down256 * down256
  val ln512 = 512.0 * Math.ln 2.0

  fun isZero ((r, _) : xreal) = Real.== (r, 0.0)

  fun norm (r, k) : xreal =
    let val a = Real.abs r
    in
      if a >= up256 then norm (r * down512, k + 1)
      else if a < down256 andalso a > 0.0 then norm (r * up512, k - 1)
      else (r, k)
    end

  val zero : xreal = (0.0, 0)
  fun toX r = norm (r, 0)

  fun toReal ((r, k) : xreal) =
    if k = 0 orelse Real.== (r, 0.0) then r
    else if k < ~3 then 0.0
    else if k < 0 then toReal (r * down512, k + 1)
    else toReal (r * up512, k - 1)

  fun mul ((r, k) : xreal, (s, j) : xreal) = norm (r * s, k + j)

  (* Exponents two or more apart differ by a factor of at least 2^512. *)
  fun add (x as (r, k) : xreal, y as (s, j) : xreal) =
    if isZero y then x
    else if isZero x then y
    else if k = j then norm (r + s, k)
    else if k = j + 1 then norm (r + s * down512, k)
    else if j = k + 1 then norm (r * down512 + s, j)
    else if k > j then x
    else y

  (* 1 / x, or 0 when x is not positive. *)
  fun recip ((r, k) : xreal) = if r <= 0.0 then zero else norm (1.0 / r, ~k)

  (* ln x, with ln 0 = -inf. *)
  fun lnX ((r, k) : xreal) =
    if k = 0 orelse r <= 0.0 then safeLn r else Math.ln r + Real.fromInt k * ln512

  fun sumX v = Array.foldl (fn (x, acc) => add (acc, x)) zero v

  fun listToArray xs = Array.fromList xs

  fun arrayToList a = Array.foldr (fn (x, acc) => x :: acc) [] a

  (* --- construction --- *)

  fun make { numStates, numObs, init, trans, emit } =
    let
      val () = if numStates <= 0 then raise Hmm "numStates must be positive" else ()
      val () = if numObs <= 0 then raise Hmm "numObs must be positive" else ()
      val () =
        if List.length init <> numStates then
          raise Hmm "init length <> numStates" else ()
      val () =
        if List.length trans <> numStates then
          raise Hmm "trans must have numStates rows" else ()
      val () =
        if List.exists (fn r => List.length r <> numStates) trans then
          raise Hmm "trans rows must have numStates columns" else ()
      val () =
        if List.length emit <> numStates then
          raise Hmm "emit must have numStates rows" else ()
      val () =
        if List.exists (fn r => List.length r <> numObs) emit then
          raise Hmm "emit rows must have numObs columns" else ()
      val () = checkDist "init" init
      val () = List.app (checkDist "trans row") trans
      val () = List.app (checkDist "emit row") emit
    in
      { ns = numStates
      , no = numObs
      , pi = listToArray init
      , a  = M.fromRows trans
      , b  = M.fromRows emit }
    end

  (* --- accessors --- *)

  fun numStates ({ ns, ... } : t) = ns
  fun numObs ({ no, ... } : t) = no
  fun init ({ pi, ... } : t) = arrayToList pi
  fun trans ({ a, ... } : t) = M.toRows a
  fun emit ({ b, ... } : t) = M.toRows b

  (* Emission probability b_i(ob): state i emitting symbol ob. *)
  fun emitP ({ b, no, ... } : t) i ob =
    if ob < 0 orelse ob >= no then
      raise Hmm ("observation symbol out of range: " ^ Int.toString ob)
    else M.sub (b, i, ob)

  fun aP ({ a, ... } : t) i j = M.sub (a, i, j)
  fun piP ({ pi, ... } : t) i = Array.sub (pi, i)

  (* --- scaled forward recursion ---

     Returns the scaled alpha vectors `alphas` (one array per time step, each
     summing to 1) and the per-time scale factors `cs` (each is 1 / sum of the
     unscaled alpha column). The log-likelihood is -sum ln(c_t). A sum of 0
     means the model cannot emit the sequence; its factor, that column and all
     later ones are then 0. *)
  fun forwardScaled (model as { ns, ... } : t) obs =
    let
      fun normalize v =
        let
          val c = recip (sumX v)
          val () = Array.modify (fn x => mul (x, c)) v
        in
          c
        end

      fun stepInit ob =
        let
          val v = Array.tabulate
                    (ns, fn i => mul (toX (piP model i), toX (emitP model i ob)))
          val c = normalize v
        in
          (v, c)
        end

      fun stepNext (prev, ob) =
        let
          val v =
            Array.tabulate
              (ns, fn j =>
                 let
                   val s =
                     List.foldl
                       (fn (i, acc) => add (acc, mul (Array.sub (prev, i), toX (aP model i j))))
                       zero (List.tabulate (ns, fn i => i))
                 in
                   mul (s, toX (emitP model j ob))
                 end)
          val c = normalize v
        in
          (v, c)
        end

      fun loop (prev, [], alphas, cs) = (List.rev alphas, List.rev cs)
        | loop (prev, ob :: rest, alphas, cs) =
            let val (v, c) = stepNext (prev, ob)
            in loop (v, rest, v :: alphas, c :: cs) end
    in
      case obs of
        [] => ([], [])
      | o0 :: rest =>
          let val (v0, c0) = stepInit o0
          in loop (v0, rest, [v0], [c0]) end
    end

  (* ln P(obs) from the forward scale factors: -inf if any of them is 0. *)
  fun logLikFromScales cs =
    if List.exists isZero cs then Real.negInf
    else List.foldl (fn (c, acc) => acc - lnX c) 0.0 cs

  fun forward model obs = logLikFromScales (#2 (forwardScaled model obs))

  (* sum_j w(j) b_j(ob) next(j): one step of the backward recursion. *)
  fun weigh (model as { ns, ... } : t) (w, ob, next) =
    List.foldl
      (fn (j, acc) =>
         add (acc, mul (mul (toX (w j), toX (emitP model j ob)), Array.sub (next, j))))
      zero (List.tabulate (ns, fn j => j))

  (* --- backward recursion ---

     beta_{T-1}(i) = 1, beta_t(i) = sum_j a_ij b_j(o_{t+1}) beta_{t+1}(j), and
     P(obs) = sum_i pi_i b_i(o_0) beta_0(i). It shares no state with `forward`,
     so the two agreeing is a real check. *)
  fun backward (model as { ns, ... } : t) obs =
    let
      (* `rev` is the observations still to absorb, last first. *)
      fun loop (_, []) = 0.0
        | loop (beta, [o0]) = lnX (weigh model (piP model, o0, beta))
        | loop (beta, ob :: rev) =
            loop (Array.tabulate (ns, fn i => weigh model (aP model i, ob, beta)), rev)
    in
      loop (Array.array (ns, toX 1.0), List.rev obs)
    end

  (* --- Viterbi (log-space) --- *)

  fun viterbi (model as { ns, ... } : t) obs =
    case obs of
      [] => ([], 0.0)
    | o0 :: rest =>
        let
          val negInf = Real.negInf

          (* delta_0(i) = ln pi_i + ln b_i(o_0). *)
          val delta0 =
            Array.tabulate (ns, fn i => safeLn (piP model i) + safeLn (emitP model i o0))

          (* For each step keep the running delta column and a backpointer
             column (best predecessor for each current state). *)
          fun step (prevDelta, ob) =
            let
              val back = Array.array (ns, 0)
              val delta =
                Array.tabulate
                  (ns, fn j =>
                     let
                       fun best (i, (bv, bi)) =
                         let val v = Array.sub (prevDelta, i) + safeLn (aP model i j)
                         in if v > bv then (v, i) else (bv, bi) end
                       val (bv, bi) =
                         List.foldl best (negInf, 0) (List.tabulate (ns, fn i => i))
                       val () = Array.update (back, j, bi)
                     in
                       bv + safeLn (emitP model j ob)
                     end)
            in
              (delta, back)
            end

          fun loop (prevDelta, [], backs) = (prevDelta, List.rev backs)
            | loop (prevDelta, ob :: more, backs) =
                let val (d, b) = step (prevDelta, ob)
                in loop (d, more, b :: backs) end

          val (deltaT, backs) = loop (delta0, rest, [])

          (* Best terminal state and its log-probability. *)
          fun argmax v =
            let
              fun go (i, (bv, bi)) =
                let val x = Array.sub (v, i)
                in if x > bv then (x, i) else (bv, bi) end
            in
              List.foldl go (negInf, 0) (List.tabulate (Array.length v, fn i => i))
            end

          val (bestLp, bestLast) = argmax deltaT

          (* Backtrace through the recorded backpointer columns. *)
          val backsArr = Array.fromList backs
          fun trace (t, cur, acc) =
            if t < 0 then cur :: acc
            else
              let val prev = Array.sub (Array.sub (backsArr, t), cur)
              in trace (t - 1, prev, cur :: acc) end

          val path = trace (Array.length backsArr - 1, bestLast, [])
        in
          (path, bestLp)
        end

  (* --- Baum-Welch (EM) ---

     For each EM pass we accumulate, over all training sequences, the expected
     transition counts, expected emission counts, and initial-state expectations
     using the scaled forward/backward variables, then renormalise into a new
     pi, A and B. The iteration count is fixed by the caller, so the result is
     deterministic. *)

  fun reestimate (model as { ns, no, ... } : t) seqs =
    let
      (* Accumulators. *)
      val piAcc = Array.array (ns, zero)
      val aNum = Array.array (ns * ns, zero)   (* expected i->j transitions *)
      val aDen = Array.array (ns, zero)        (* expected time in i (for trans) *)
      val bNum = Array.array (ns * no, zero)   (* expected emissions i,k *)
      val bDen = Array.array (ns, zero)        (* expected time in i (for emit) *)

      fun aIdx (i, j) = i * ns + j
      fun bIdx (i, k) = i * no + k
      fun bump (acc, i, x) = Array.update (acc, i, add (Array.sub (acc, i), x))

      fun processSeq obs =
        case obs of
          [] => ()
        | _ =>
            let
              val obsArr = Array.fromList obs
              val tN = Array.length obsArr

              val (alphas, cs) = forwardScaled model obs
              val alphaArr = Array.fromList alphas      (* tN scaled vectors *)
              val csArr = Array.fromList cs

              (* Scaled backward, using the same scale factors as forward. All
                 zero up to a step whose factor is 0, so an impossible sequence
                 contributes nothing. *)
              fun scaleVec (v, c) = (Array.modify (fn x => mul (x, c)) v; v)
              val betas = Array.array (tN, Array.array (0, zero))
              val () = Array.update (betas, tN - 1,
                         scaleVec (Array.array (ns, toX 1.0), Array.sub (csArr, tN - 1)))
              fun fillBeta t =
                if t < 0 then ()
                else
                  let
                    val ob = Array.sub (obsArr, t + 1)
                    val next = Array.sub (betas, t + 1)
                    val v = Array.tabulate (ns, fn i => weigh model (aP model i, ob, next))
                  in
                    Array.update (betas, t, scaleVec (v, Array.sub (csArr, t)));
                    fillBeta (t - 1)
                  end
              val () = if tN >= 2 then fillBeta (tN - 2) else ()

              (* gamma_t(i) proportional to alpha_t(i) * beta_t(i); since both
                 are scaled consistently, gamma_t(i) = alpha*beta / sum_i(...) *)
              fun gammaAt t =
                let
                  val al = Array.sub (alphaArr, t)
                  val be = Array.sub (betas, t)
                  val raw = Array.tabulate (ns, fn i => mul (Array.sub (al, i), Array.sub (be, i)))
                in
                  scaleVec (raw, recip (sumX raw))
                end

              (* Accumulate gamma over time into pi (t=0), emission counts and
                 the emission denominator. *)
              fun accumGamma t =
                if t >= tN then ()
                else
                  let
                    val g = gammaAt t
                    val ob = Array.sub (obsArr, t)
                    val () =
                      if t = 0 then
                        List.app (fn i => bump (piAcc, i, Array.sub (g, i)))
                          (List.tabulate (ns, fn i => i))
                      else ()
                    val () =
                      List.app (fn i =>
                        let val gi = Array.sub (g, i) in
                          bump (bNum, bIdx (i, ob), gi);
                          bump (bDen, i, gi)
                        end)
                        (List.tabulate (ns, fn i => i))
                  in
                    accumGamma (t + 1)
                  end
              val () = accumGamma 0

              (* xi_t(i,j) for t = 0 .. tN-2, proportional to
                 alpha_t(i) a_ij b_j(o_{t+1}) beta_{t+1}(j). *)
              fun accumXi t =
                if t >= tN - 1 then ()
                else
                  let
                    val al = Array.sub (alphaArr, t)
                    val be1 = Array.sub (betas, t + 1)
                    val o1 = Array.sub (obsArr, t + 1)
                    val raw = Array.array (ns * ns, zero)
                    val () =
                      List.app (fn i =>
                        List.app (fn j =>
                          Array.update (raw, aIdx (i, j),
                            mul (mul (mul (Array.sub (al, i), toX (aP model i j)),
                                      toX (emitP model j o1)), Array.sub (be1, j))))
                          (List.tabulate (ns, fn j => j)))
                        (List.tabulate (ns, fn i => i))
                    val inv = recip (sumX raw)
                    val () =
                      List.app (fn i =>
                        List.app (fn j =>
                          let val xij = mul (Array.sub (raw, aIdx (i, j)), inv) in
                            bump (aNum, aIdx (i, j), xij);
                            bump (aDen, i, xij)
                          end)
                          (List.tabulate (ns, fn j => j)))
                        (List.tabulate (ns, fn i => i))
                  in
                    accumXi (t + 1)
                  end
              val () = accumXi 0
            in
              ()
            end

      val () = List.app processSeq seqs

      (* Number of sequences that contributed to pi (nonempty ones). *)
      val nSeq = List.length (List.filter (fn s => not (List.null s)) seqs)
      val nSeqR = Real.fromInt (if nSeq = 0 then 1 else nSeq)

      (* Build new pi, A, B; fall back to the old row if a denominator is 0 so
         the model stays a valid (normalized) HMM. *)
      val oldPi = #pi model
      val newPi =
        List.tabulate (ns, fn i =>
          let val v = toReal (Array.sub (piAcc, i)) / nSeqR
          in v end)
      (* Renormalize pi defensively. *)
      val piSum = sumList newPi
      val newPi = if piSum <= 0.0 then arrayToList oldPi
                  else List.map (fn x => x / piSum) newPi

      (* num / den. Both may be far below the range of `real`; the quotient,
         being a probability, is not above it. *)
      fun ratio ((r, k), (s, j)) = toReal (norm (r / s, k - j))
      fun newRowA i =
        let val den = Array.sub (aDen, i) in
          if #1 den <= 0.0 then List.tabulate (ns, fn j => aP model i j)
          else List.tabulate (ns, fn j => ratio (Array.sub (aNum, aIdx (i, j)), den))
        end
      fun newRowB i =
        let val den = Array.sub (bDen, i) in
          if #1 den <= 0.0 then List.tabulate (no, fn k => emitP model i k)
          else List.tabulate (no, fn k => ratio (Array.sub (bNum, bIdx (i, k)), den))
        end

      val newTrans = List.tabulate (ns, newRowA)
      val newEmit = List.tabulate (ns, newRowB)

      (* Renormalize each row defensively against tiny drift. *)
      fun renorm row =
        let val s = sumList row
        in if s <= 0.0 then row else List.map (fn x => x / s) row end
    in
      { ns = ns
      , no = no
      , pi = listToArray (renorm newPi)
      , a  = M.fromRows (List.map renorm newTrans)
      , b  = M.fromRows (List.map renorm newEmit) }
    end

  fun baumWelch model seqs { iters } =
    let
      fun loop (m, k) = if k <= 0 then m else loop (reestimate m seqs, k - 1)
    in
      if iters <= 0 then model else loop (model, iters)
    end
end
