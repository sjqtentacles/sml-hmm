(* hmm.sml

   Hidden Markov Models in pure Standard ML. See hmm.sig for the contract.

   The transition matrix A and emission matrix B are held as dense
   `Matrix.t` values from the vendored `sml-matrix` (A is numStates x numStates,
   B is numStates x numObs); the initial distribution pi is a `real array`.
   Storing A and B in the matrix type keeps all the model's linear algebra in
   one well-tested place and is what distinguishes the implementation from the
   plain Markov-chain library.

   `forward` uses the *scaled* recursion: at each time step the column of
   probabilities is renormalised to sum to 1 and its sum recorded, so the
   log-likelihood is the sum of the logs of those sums. This avoids underflow on
   long sequences and makes the result numerically identical across MLton and
   Poly/ML. `backward` and Viterbi run entirely in log-space. Baum-Welch uses the scaled forward/backward quantities for its
   E-step. *)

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

  (* ln (sum of exp x) without leaving log-space; -inf for no terms or when
     every term is -inf. *)
  fun logSumExp xs =
    let
      val m = List.foldl (fn (x, acc) => if x > acc then x else acc) Real.negInf xs
    in
      if Real.isFinite m
      then m + Math.ln (sumList (List.map (fn x => Math.exp (x - m)) xs))
      else m
    end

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

     Returns the scaled alpha vectors `alphas` (one real array per time step,
     each summing to 1) and the column sums `ss` they were divided by. The
     log-likelihood is sum ln(s_t). A sum of 0 means the model cannot emit the
     sequence; that column and all later ones are then zero. The sums are kept
     rather than their reciprocals, which overflow for a tiny sum. *)
  fun forwardScaled (model as { ns, ... } : t) obs =
    let
      fun normalize v =
        let
          val s = Array.foldl (fn (x, acc) => x + acc) 0.0 v
          val () = if s <= 0.0 then Array.modify (fn _ => 0.0) v
                   else Array.modify (fn x => x / s) v
        in
          s
        end

      fun stepInit ob =
        let
          val v = Array.tabulate (ns, fn i => piP model i * emitP model i ob)
          val s = normalize v
        in
          (v, s)
        end

      fun stepNext (prev, ob) =
        let
          val v =
            Array.tabulate
              (ns, fn j =>
                 let
                   val s =
                     List.foldl
                       (fn (i, acc) => acc + Array.sub (prev, i) * aP model i j)
                       0.0 (List.tabulate (ns, fn i => i))
                 in
                   s * emitP model j ob
                 end)
          val s = normalize v
        in
          (v, s)
        end

      fun loop (prev, [], alphas, ss) = (List.rev alphas, List.rev ss)
        | loop (prev, ob :: rest, alphas, ss) =
            let val (v, s) = stepNext (prev, ob)
            in loop (v, rest, v :: alphas, s :: ss) end
    in
      case obs of
        [] => ([], [])
      | o0 :: rest =>
          let val (v0, s0) = stepInit o0
          in loop (v0, rest, [v0], [s0]) end
    end

  (* ln P(obs) from the forward column sums: -inf if any of them is 0. *)
  fun logLikFromSums ss =
    List.foldl (fn (s, acc) => acc + safeLn s) 0.0 ss

  fun forward model obs = logLikFromSums (#2 (forwardScaled model obs))

  (* --- backward recursion (log-space) ---

     beta_{T-1}(i) = 1, beta_t(i) = sum_j a_ij b_j(o_{t+1}) beta_{t+1}(j), and
     P(obs) = sum_i pi_i b_i(o_0) beta_0(i). It shares nothing with `forward`,
     so the two agreeing is a real check. Rescaling each column would not do
     here: a state that explains the later symbols badly can be the only one
     the earlier symbols allow, and its entry would underflow. *)
  fun backward (model as { ns, ... } : t) obs =
    let
      val states = List.tabulate (ns, fn i => i)

      (* ln sum_j w(j) b_j(ob) beta(j), where `beta` holds logs. *)
      fun weigh (w, ob, beta) =
        logSumExp
          (List.map (fn j => safeLn (w j) + safeLn (emitP model j ob) + Array.sub (beta, j))
             states)

      (* `rev` is the observations still to absorb, last first. *)
      fun loop (_, []) = 0.0
        | loop (beta, [o0]) = weigh (piP model, o0, beta)
        | loop (beta, ob :: rev) =
            loop (Array.tabulate (ns, fn i => weigh (aP model i, ob, beta)), rev)
    in
      loop (Array.array (ns, 0.0), List.rev obs)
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
      val piAcc = Array.array (ns, 0.0)
      val aNum = Array.array (ns * ns, 0.0)   (* expected i->j transitions *)
      val aDen = Array.array (ns, 0.0)        (* expected time in i (for trans) *)
      val bNum = Array.array (ns * no, 0.0)   (* expected emissions i,k *)
      val bDen = Array.array (ns, 0.0)        (* expected time in i (for emit) *)

      fun aIdx (i, j) = i * ns + j
      fun bIdx (i, k) = i * no + k

      fun processSeq obs =
        case obs of
          [] => ()
        | _ =>
            let
              val obsArr = Array.fromList obs
              val tN = Array.length obsArr

              val (alphas, ss) = forwardScaled model obs
              val alphaArr = Array.fromList alphas      (* tN scaled vectors *)
              val ssArr = Array.fromList ss

              (* Scaled backward: beta_t is divided by the forward column sums
                 of the later steps. All zero before a step whose sum is 0, so
                 an impossible sequence contributes nothing. *)
              val betas = Array.array (tN, Array.array (0, 0.0))
              val () = Array.update (betas, tN - 1, Array.array (ns, 1.0))
              fun fillBeta t =
                if t < 0 then ()
                else
                  let
                    val ob = Array.sub (obsArr, t + 1)
                    val s = Array.sub (ssArr, t + 1)
                    val next = Array.sub (betas, t + 1)
                    val v =
                      Array.tabulate
                        (ns, fn i =>
                           List.foldl
                             (fn (j, acc) =>
                                acc + aP model i j * emitP model j ob * Array.sub (next, j))
                             0.0 (List.tabulate (ns, fn j => j)))
                  in
                    Array.modify (fn x => if s <= 0.0 then 0.0 else x / s) v;
                    Array.update (betas, t, v); fillBeta (t - 1)
                  end
              val () = if tN >= 2 then fillBeta (tN - 2) else ()

              (* gamma_t(i) proportional to alpha_t(i) * beta_t(i); since both
                 are scaled consistently, gamma_t(i) = alpha*beta / sum_i(...) *)
              fun gammaAt t =
                let
                  val al = Array.sub (alphaArr, t)
                  val be = Array.sub (betas, t)
                  val raw = Array.tabulate (ns, fn i => Array.sub (al, i) * Array.sub (be, i))
                  val s = Array.foldl (fn (x, acc) => x + acc) 0.0 raw
                in
                  Array.modify (fn x => if s <= 0.0 then 0.0 else x / s) raw; raw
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
                        List.app (fn i =>
                          Array.update (piAcc, i, Array.sub (piAcc, i) + Array.sub (g, i)))
                          (List.tabulate (ns, fn i => i))
                      else ()
                    val () =
                      List.app (fn i =>
                        let val gi = Array.sub (g, i) in
                          Array.update (bNum, bIdx (i, ob), Array.sub (bNum, bIdx (i, ob)) + gi);
                          Array.update (bDen, i, Array.sub (bDen, i) + gi)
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
                    val raw = Array.array (ns * ns, 0.0)
                    val () =
                      List.app (fn i =>
                        List.app (fn j =>
                          Array.update (raw, aIdx (i, j),
                            Array.sub (al, i) * aP model i j
                            * emitP model j o1 * Array.sub (be1, j)))
                          (List.tabulate (ns, fn j => j)))
                        (List.tabulate (ns, fn i => i))
                    val s = Array.foldl (fn (x, acc) => x + acc) 0.0 raw
                    val () =
                      List.app (fn i =>
                        List.app (fn j =>
                          let val x = Array.sub (raw, aIdx (i, j))
                              val xij = if s <= 0.0 then 0.0 else x / s in
                            Array.update (aNum, aIdx (i, j), Array.sub (aNum, aIdx (i, j)) + xij);
                            Array.update (aDen, i, Array.sub (aDen, i) + xij)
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
          let val v = Array.sub (piAcc, i) / nSeqR
          in v end)
      (* Renormalize pi defensively. *)
      val piSum = sumList newPi
      val newPi = if piSum <= 0.0 then arrayToList oldPi
                  else List.map (fn x => x / piSum) newPi

      fun newRowA i =
        let val den = Array.sub (aDen, i) in
          if den <= 0.0 then List.tabulate (ns, fn j => aP model i j)
          else List.tabulate (ns, fn j => Array.sub (aNum, aIdx (i, j)) / den)
        end
      fun newRowB i =
        let val den = Array.sub (bDen, i) in
          if den <= 0.0 then List.tabulate (no, fn k => emitP model i k)
          else List.tabulate (no, fn k => Array.sub (bNum, bIdx (i, k)) / den)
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
