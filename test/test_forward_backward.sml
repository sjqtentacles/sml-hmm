(* test_forward_backward.sml -- the forward and backward likelihood algorithms.

   A classic tiny weather/umbrella HMM with two hidden states and three
   observation symbols:

     states : 0 = Rainy, 1 = Sunny
     obs    : 0 = walk,  1 = shop, 2 = clean
     init   pi = [0.6, 0.4]
     trans  A  = [[0.7, 0.3],
                  [0.4, 0.6]]
     emit   B  = [[0.1, 0.4, 0.5],   (* Rainy *)
                  [0.6, 0.3, 0.1]]   (* Sunny *)

   Closed-form likelihoods (computed by hand from the forward recursion):

     P([0])    = pi . B(:,0) = 0.6*0.1 + 0.4*0.6 = 0.30
     P([0,2])  = 0.069 + 0.0162 = 0.0852    (see the README derivation)

   `forward` and `backward` are exposed in log-space; exponentiating recovers
   the true probabilities. The defining identity is that the two agree on the
   total likelihood of any observation sequence, which we check with a loose
   tolerance (never string equality on reals). *)

structure ForwardBackwardTests =
struct
  open Support
  structure H = Hmm

  val tol = 1E~12

  val model =
    H.make
      { numStates = 2
      , numObs    = 3
      , init      = [0.6, 0.4]
      , trans     = [[0.7, 0.3], [0.4, 0.6]]
      , emit      = [[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]] }

  (* forward/backward are log-likelihoods; convert to plain probability. *)
  fun lik obs = Math.exp (H.forward model obs)

  fun run () =
    let
      val () = Harness.section "accessors round-trip the constructor inputs"
      val () = Harness.checkInt "numStates" (2, H.numStates model)
      val () = Harness.checkInt "numObs" (3, H.numObs model)
      val () = checkApprox "init[0]" (0.6, List.nth (H.init model, 0))
      val () = checkApprox "init[1]" (0.4, List.nth (H.init model, 1))
      val () = checkApprox "trans[0][1]" (0.3, List.nth (List.nth (H.trans model, 0), 1))
      val () = checkApprox "emit[1][0]" (0.6, List.nth (List.nth (H.emit model, 1), 0))

      val () = Harness.section "forward: closed-form likelihoods"
      val () = checkApproxTol tol "P([0]) = 0.30" (0.30, lik [0])
      val () = checkApproxTol tol "P([0,2]) = 0.0852" (0.0852, lik [0, 2])

      val () = Harness.section "forward and backward agree on the total likelihood"
      val seqs = [[0], [1], [2], [0, 2], [1, 0, 2], [2, 2, 1, 0, 0, 1]]
      val () =
        List.app
          (fn obs =>
             checkApproxTol tol
               ("fwd = bwd on " ^ Int.toString (List.length obs) ^ "-obs seq")
               (H.forward model obs, H.backward model obs))
          seqs

      val () = Harness.section "likelihood lies in [0,1] and longer sequences are rarer"
      val () = Harness.check "P([0]) <= 1" (lik [0] <= 1.0 + tol)
      val () = Harness.check "P([0,2]) <= P([0])" (lik [0, 2] <= lik [0])
      val () = Harness.check "P([0,2]) > 0" (lik [0, 2] > 0.0)

      val () = Harness.section "impossible sequences have log-likelihood -inf"
      fun isNegInf x = Real.== (x, Real.negInf)
      (* starts in state 0, which emits only 0, then moves to state 1 for good,
         which emits only 1 *)
      val strict =
        H.make { numStates = 2, numObs = 2, init = [1.0, 0.0]
               , trans = [[0.0, 1.0], [0.0, 1.0]]
               , emit = [[1.0, 0.0], [0.0, 1.0]] }
      val () =
        List.app
          (fn (name, obs) =>
             ( Harness.check ("forward: " ^ name) (isNegInf (H.forward strict obs))
             ; Harness.check ("backward: " ^ name) (isNegInf (H.backward strict obs))
             ; Harness.check ("viterbi: " ^ name) (isNegInf (#2 (H.viterbi strict obs))) ))
          [ ("impossible first symbol", [1]), ("impossible last symbol", [0, 0])
          , ("impossible middle symbol", [0, 0, 1]) ]
      val () = checkApproxTol tol "forward: certain sequence" (0.0, H.forward strict [0, 1, 1])
      val () = checkApproxTol tol "backward: certain sequence" (0.0, H.backward strict [0, 1, 1])

      val () = Harness.section "tiny probabilities do not overflow the scaling"
      (* 1e-310 is subnormal, and its reciprocal is not finite *)
      val tiny =
        H.make { numStates = 1, numObs = 2, init = [1.0], trans = [[1.0]]
               , emit = [[1E~155 * 1E~155, 1.0]] }
      val lnTiny = ~310.0 * Math.ln 10.0
      val () = checkApproxTol 1E~6 "forward: ln 1e-310" (lnTiny, H.forward tiny [0])
      val () = checkApproxTol 1E~6 "backward: ln 1e-310" (lnTiny, H.backward tiny [0])
      val () = checkApproxTol 1E~6 "forward: twice, then a likely symbol"
                 (2.0 * lnTiny, H.forward tiny [0, 0, 1])
      val fitted = H.baumWelch tiny [[0, 0, 1]] { iters = 1 }
      val () = checkApproxTol tol "baumWelch: emission of the tiny symbol"
                 (2.0 / 3.0, List.nth (List.nth (H.emit fitted, 0), 0))

      val () = Harness.section "backward is a recursion of its own"
      (* P(obs) summed over every state path, without scaling or logs *)
      fun brute obs =
        let
          val states = [0, 1]
          fun a (i, j) = List.nth (List.nth (H.trans model, i), j)
          fun b (i, k) = List.nth (List.nth (H.emit model, i), k)
          fun sum f = List.foldl (fn (i, acc) => acc + f i) 0.0 states
          fun from (_, []) = 1.0
            | from (i, ob :: rest) = sum (fn j => a (i, j) * b (j, ob) * from (j, rest))
        in
          case obs of
              [] => 1.0
            | ob :: rest => sum (fn i => List.nth (H.init model, i) * b (i, ob) * from (i, rest))
        end
      val () =
        List.app
          (fn obs =>
             checkApproxTol tol
               ("backward = sum over paths, " ^ Int.toString (List.length obs) ^ " obs")
               (Math.ln (brute obs), H.backward model obs))
          [[2], [1, 0, 2], [2, 2, 1, 0, 0, 1]]
      (* Two states that never mix. Only state 0 may start, though state 1
         explains the symbols far better: P = 0.01^200. *)
      fun apart init =
        H.make { numStates = 2, numObs = 2, init = init
               , trans = [[1.0, 0.0], [0.0, 1.0]]
               , emit = [[0.01, 0.99], [0.99, 0.01]] }
      val zeros = List.tabulate (200, fn _ => 0)
      val () = checkApproxTol 1E~6 "backward keeps a state the later symbols disfavour"
                 (200.0 * Math.ln 0.01, H.backward (apart [1.0, 0.0]) zeros)
      (* State 0 wins in the end, after 200 symbols that favour state 1. *)
      val late = zeros @ List.tabulate (1000, fn _ => 1)
      val () = checkApproxTol 1E~6 "backward keeps a state the earlier symbols disfavour"
                 (Math.ln 0.5 + 200.0 * Math.ln 0.01 + 1000.0 * Math.ln 0.99,
                  H.backward (apart [0.5, 0.5]) late)

      val () = Harness.section "forward and baum-welch keep states that underflow a real"
      val () = checkApproxTol 1E~6 "forward keeps a state the earlier symbols disfavour"
                 (Math.ln 0.5 + 200.0 * Math.ln 0.01 + 1000.0 * Math.ln 0.99,
                  H.forward (apart [0.5, 0.5]) late)
      (* The states never mix, so each one's emissions become the symbol
         frequencies, and all of the weight goes to state 0. *)
      val late1 = H.baumWelch (apart [0.5, 0.5]) [late] { iters = 1 }
      val () = checkApproxTol tol "baumWelch: the state that wins in the end starts"
                 (1.0, List.nth (H.init late1, 0))
      val () = checkApproxTol tol "baumWelch: its emissions"
                 (1.0 / 6.0, List.nth (List.nth (H.emit late1, 0), 0))
      val () = checkApproxTol tol "baumWelch: the other state's emissions"
                 (1.0 / 6.0, List.nth (List.nth (H.emit late1, 1), 0))
      (* State 1 cannot start, yet explains the symbols 99^200 times better. *)
      val only0 = H.baumWelch (apart [1.0, 0.0]) [zeros] { iters = 1 }
      val () = checkApproxTol tol "baumWelch: an unreachable state does not overflow"
                 (1.0, List.nth (List.nth (H.emit only0, 0), 0))
      val () = checkApproxTol tol "baumWelch: nor does it gain weight"
                 (0.0, List.nth (H.init only0, 1))

      val () = Harness.section "make rejects NaN and infinite probabilities"
      val inf = 1.0 / 0.0
      val nan = inf - inf
      fun rejects name (init, trans, emit) =
        Harness.check name
          ((ignore (H.make { numStates = 2, numObs = 2, init = init, trans = trans
                           , emit = emit }); false)
           handle H.Hmm _ => true)
      val half = [0.5, 0.5]
      val () = rejects "NaN in init" ([nan, 1.0], [half, half], [half, half])
      val () = rejects "NaN in trans" (half, [half, [1.0, nan]], [half, half])
      val () = rejects "NaN in emit" (half, [half, half], [[nan, nan], half])
      val () = rejects "infinity in emit" (half, [half, half], [half, [inf, 0.0]])
    in
      ()
    end
end
