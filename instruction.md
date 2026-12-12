# instruction.md

## Project overview
  
- Create two Primal-dual interior point algorithm solvers with Nesterov-Todd direction
  - a feasible Primal-dual interior algorithms
  - A primal-dual embedding to find a feasible solution with dual gap = $mu$
- A layered long-step path-following solver for the LP with log terms in the objective,
  $\min c_l^\top x_l - \sum_j d_j \log x_{l,j}$ (`logdet_ipm`, Tsuchiya–Xia 2007)
- First find a feasible solution with duality gap $mu > 0$ and use a feasible interior-point algorithm to find an optimal solution.
- Input:
  - $x_l$: linear variable: constraints can be diagonal, sparse, or dense, or mix of them
  - $x_{soc}$: second-order cones variables: constraints are block structure
  - $x_{sdc}$: semi-definte cones variables: block structure
- $\min c_l ^ x_l + c_soc ^ x_{soc} + c_sdc ^ x_{sdc} s.t. [A_l A_{soc} A_{sdc}] [x_l x_{soc} x_{sdc}]^T = [b_l b_{soc} b_{sdc}]^T$ with $x_l$ is in non-negative orthant, and $X_{soc}$ is in second-order cones, and $x_{sdc}$ is in semi-definite cones.
- Linear constraint can be diagonal, sparse, and dense.
- sparse linear and SOC part can be exploited by product-cholesky factorization
- Use mizuno-todd-ye predictor corrector algorithm or Mehrotra predictor-corrector algorithm
- step size should be theoretically confirmed range.
- Iterations stop when no proper improvement of duality gap is obseverd, or some numerical error such as cholesky factorization failure is observed
- Supported platforms: macos

## Language and standard
- Python (cpython 3.12) with numpy, scipy, etc

## Build and test
- 

## Code style
- Follow Python standard

## Memory and resource management
- No raw `new` or `delete`. Use `std::unique_ptr`, `std::shared_ptr`, or containers.
- Follow RAII for files, locks, sockets, and other resources.
- Pass large objects by `const&` or move them. Do not return raw pointers that own memory.

## Error handling
- Use <exceptions | `std::expected` | error codes> as the project convention: <state which one>.
- Never silently swallow errors. Log or propagate them.

## Testing
- Test framework: <GoogleTest | Catch2 | doctest>. Put tests under `tests/`, mirroring the `src/` layout.
- Every bug fix needs a regression test.
- Do not weaken or delete existing tests to make them pass.

## Things to avoid
- Do not add third-party dependencies without asking first.
- Do not modify files under `third_party/` or generated code under `build/`.
- Do not use `using namespace std;` in headers.
- Do not disable compiler warnings with pragmas unless there is a comment explaining why.

## Workflow
- Make small, focused changes. Explain any change that touches more than one module before making it.
- When a requirement is ambiguous, ask before writing code.