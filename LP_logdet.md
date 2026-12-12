# LP with log terms in objective.

## Problem
$\min_{x}\ c^\top x - \sum_{j} d_{j} \log x_{j}\quad\text{s.t.}\quad Ax=b,\ x\ge 0$

(Notation: `c` = linear cost vector, `d` = log-term weights, $d \ge 0$; the weighted
coordinates are $LD = \{j : d_j > 0\}$.)

## Optimality condition:
$Ax=b,\ A^\top y + s = c,$ and
 $x_j s_j = 0$ if $d_j = 0$ (no log term)
 $x_j s_j = d_j$ if $d_j > 0$ (with log term)

## The algorithm:
- Define $\{\hat{c}_i\}$ to be the distinct positive values of $d_{j}$ sorted in decreasing order
- Define the region $LD^d$ in Eq (4)
- First find the feasible point using Homogeneous self-dual embedding (`embedding_ipm`) with $\mu > \hat c_{1}$ (climbing back up the ordinary central path when the embedding's gap undercuts it)
- Until the last region which contains the optimal, the iteration aims just inside the next region; in the first, it progresses to $\mu = \hat c_{1} - \delta$, and after the iterator reaches the first region, then next it progresses to $\mu = \hat c_{2} - \delta$, ...
- After the iterator reaches the region containing the optimal point, then iterations are essentially same as self-dual ipms in LP
- The complementarity condition changes according to the location of iterator, as in (5)

## References
@article{tsuchiya2007extension,
  title={An extension of the standard polynomial-time primal-dual path-following algorithm to the weighted determinant maximization problem with semidefinite constraints},
  author={Tsuchiya, Takashi and Xia, Yu},
  journal={Pacific Journal of Optimization},
  volume={3},
  number={1},
  pages={165--182},
  year={2007}
}