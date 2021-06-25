## What is [Reinforcement Learning](https://en.wikipedia.org/wiki/Reinforcement_learning) in ML?

<img src="https://1.bp.blogspot.com/-CUAUU0XgHZk/XpnZR0rV0rI/AAAAAAAAFuM/-F22rV2OV2sHhkNMB4DkMbfx0RHqA3x6QCLcBGAsYHQ/s1600/image2.png" width="350" height="auto" />

(Source: [Ali Mousavi, 2020](https://ai.googleblog.com/2020/04/off-policy-estimation-for-infinite.html))

Reinforcement learning is learning what to do and map situations to actions that lead to the maximized numerical reward signal with a given task or problem statement in mind. The learner is not given an idea of the actions to take but instead "learns" to discover which action to take that yields the maximum reward.

Some of the key terms are,

- **Agent**: Entity that perceives and explores the environment and acts upon it.
- **Environment**: Situation in which the agent is present or surrounded by and learns from.
- **Action**: Actions that are moves taken by the agent within the environment.
- **State**: Situation returned by the environment after each action taken by the agent.
- **Reward**: Feedback returned to the agent from the environment to evaluate the action of the agent.
- **Policy**: Strategy applied by the agent for the next action based on the current state, and it can be a simple function or a lookup table.
- **Value**: Expected long-term return with discount factor opposed to the short-term reward.
- **Discount**: Factor to reduce the long-term reward for adjustment (e.g. adjustment for a short-sighted robot that cannot optimize sum reward with uncertainty when it would be powered off).
- **Model**: Mimics the behavior of the environment so that inferences can be made on how the environment will behave with the help of the model, which is useful for planning in consideration of all future situations before implementation.

Types of tasks,

- **Episodic**: Have a terminal state and each episode is independent (e.g. racing game).
- **Continuous**: Does not have a terminate state and task goes on and on (e.g. improving to code well).


### Approaches in Implementation

<img src="https://editor.analyticsvidhya.com/uploads/260186.jpg" width="400" height="auto" />

(Source: [PRATHIMA23, 2021](https://www.analyticsvidhya.com/blog/2021/02/introduction-to-reinforcement-learning-for-beginners/))

<img src="https://lilianweng.github.io/lil-log/assets/images/RL_algorithm_categorization.png" width="400" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/02/19/a-long-peek-into-reinforcement-learning.html))

There are mainly three ways to implement,

1. **[Value-based](https://jonathan-hui.medium.com/rl-value-learning-24f52b49c36d)**: The approach is to find the optimal value function that gives the maximum value at a state under any policy, which the agent expects the long-term return at any state(s) under its policy.
    - Examples are Q-learning, [SARSA](https://en.wikipedia.org/wiki/State%E2%80%93action%E2%80%93reward%E2%80%93state%E2%80%93action), and TD learning.

2. **[Policy-based](https://jonathan-hui.medium.com/rl-policy-gradients-explained-9b13b688b146)**: The approach is to find the optimal policy that gives the maximum future rewards without using the value function. The agent tries to apply such a policy that the action performed in each step helps to maximize the future reward.
    - Algorithms that are not policy-based are called off-policy (and the converse is called on-policy).
    - There are mainly two types of policy:
        - Deterministic (Determined): The same action is produced by the policy at any state.
        - Stochastic (Random): Probability determines the produced action.
    - Examples are [REINFORCE method](https://medium.com/@thechrisyoon/deriving-policy-gradients-and-implementing-reinforce-f887949bd63).

3. **[Model-based](https://jonathan-hui.medium.com/rl-model-based-reinforcement-learning-3c2b6f0aa323)**: The approach is to use a virtual model created for the environment, and let the agent explore the environment to learn from it.
    - Examples are the policy and value iterative methods.

A combined value and policy based is the **[Actor-critic algorithm](https://towardsdatascience.com/understanding-actor-critic-methods-931b97b6df3f)** (a [policy gradient](https://towardsdatascience.com/self-learning-ai-agents-iv-stochastic-policy-gradients-b53f088fce20) algorithm), where the algorithm use the policy (the actor) determines the action that must be taken in any state, and the state-action function (the critic) serves the purpose of "criticizing" the action fo the policy (the actor) by giving it a quality-value.


### Why does it differ from Supervised and Unsupervised learning?

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/01/12040633/ml_types.png" width="350" height="auto" />

(Source: [Faizan Shaikh, 2017](https://www.analyticsvidhya.com/blog/2017/01/introduction-to-reinforcement-learning-implementation/))

In supervised learning, there is an external "supervisor" who shares with the agent on who to complete the task, but for reinforcement learning, there are problems which are combinations of subtasks that the agent can perform to achieve the objective. Although there is a mapping between input and output, it differs as reinforcement learning provides a reward function that acts as feedback as opposed to supervised learning.

In unsupervised learning, there isn't a mapping from input to output, and the unsupervised learning algorithm objective is to find patterns in the data set, whereas reinforcement learning is about building a "knowledge graph" based on the constant feedback received from the reward function (positive or negative).


## [Markov decision process (MDP)](https://en.wikipedia.org/wiki/Markov_decision_process)

<img src="https://miro.medium.com/max/968/1*NoV4y5BxjGs5PZD3gZzgpw.gif" width="300" height="auto" />

(Source: [Steve Roberts, 2021](https://towardsdatascience.com/tagged/markov-decision-process))

The basic idea of the entire task is modeled as a MDP as tuple <img src="https://latex.codecogs.com/svg.latex?\large\color{White}(S, A, \rho, R, \gamma)" />.

This is the **set of environment and agent states**,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}S\color{White} = \{ s_1, s_2, ..., s_t \}" /><br>

This is the **set of actions** the agent takes,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}A\color{White} = \{ a_1, a_2, ...., a_t \}" /><br>

This is the **state transition probability matrix** (aka the probability state 1 transits to state 2),

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}\rho \color{White}= \begin{bmatrix}p_{(1,1)} & ... & p_{(1,m)} \\ ... & ... & ...\\ p_{(n,1)} & ... & p_{(n,m)} \end{bmatrix}" /><br>

The probability that action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> at state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" /> at time <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t" /> will lead to state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s^{'}" /> at time <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t+1" /> can be interpreted as such,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\rho_{(s, s^{'})}^a\color{White} = P[s_{t+1} = s^{'} | s_t = s, a_t = a]" /><br>

The Markov process is the memory-less random process (e.g. a sequence of random states). The agent starts at state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_0" /> and choose action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_0 \in A" />, which causes a random transition to the next state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_1" /> drawn from <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\rho_{(s_0,s_1)}^{a_0}" />. This process continues for state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_1" /> from <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\rho_{(s_1,s_2)}^{a_1}" /> to state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_2" />, which gives the following process,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_0 \xrightarrow[]{a_0} s_1 \xrightarrow[]{a_1} s_2 ... \xrightarrow[]{a_t} s_{t+1}" /><br>

The **reward function** that returns the immediate reward,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}R\color{White}(s, a, s^{'}) \rightarrow \mathbb{R}" /><br>

It takes in account of the current action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> and current state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" /> and next state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s^{'}" /> from the matrices provided to return the immediate reward. <img src="https://latex.codecogs.com/svg.latex?\large\color{White}r_t" /> represents the returned reward at time <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t" />.

The **discount factor** to reduce long-term reward,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}\gamma\color{White} \in [0,1]" /><br>

It has a value between `0` - `1`, and set to `0` means that more importance is given to the immediate reward, and a value of `1` means more importance is given to future rewards.

#### What are we trying to achieve?

The objective is for the agent to learn the most optimal policy that will maximize the cumulative reward instead of the immediate reward the agent, and this **total sum of reward is called returns**,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}G_t \color{White}= r_{t+1} + \gamma r_{t+2} + ... = \sum_{k=0}^{\infty}\gamma^{k} r_{t+k+1}" /><br>

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}r_{t+1}" /> is the reward received by the agent at step <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_0" /> while performing action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_0" /> to transition to another state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_1" />.

The discount factor is added for continuous tasks (think of geometric series) as it never ends, so a factor is needed for the agent to re-think about future rewards as it may sum to infinity.

Now onto the **policy**, it is a probability distribution over action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a \in A"/> for each state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s \in S"/> where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}\pi(a|s) \color{White} = P[a_t = a | s_t = s]" /><br>

This describes that if an agent at time <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t" /> follows the policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" /> then <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi(a|s)" /> is the probability that the agent is taking action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> at particular time step <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t "/>.

<img src="https://miro.medium.com/max/1400/1*FbAckmJ5lGMmK8QMolK65Q.png" width="500" height="auto" />

(Source: [Jonathan Hui, 2018](https://jonathan-hui.medium.com/rl-value-learning-24f52b49c36d) - _Value function in representation of matrix for the reward at a point after several iterations_)

The **value function** (also known as the **state-value function**) determines how good it is for an agent to stay at a particular state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s"/>. When an agent is following the policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" /> for the next states until it reaches the terminate state, it is denoted as this for any state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" />,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}v_{\pi}(s) \color{White} = E_{\pi}\left[G_t | s_t = s\right] = E_{\pi}\left[\sum_{k=0}^{\infty} {\gamma}^t r_{t+k+1} | s_t = s\right]" /><br>

This gives the expected returns starting from the initing state to the successor states based on the policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" />, and the value of a state is not stochastic even if the returns are stochastic as it is merely the expectation of returns. The terminal state will also return `0` always.

<img src="https://www.baeldung.com/wp-content/uploads/sites/4/2020/12/q-learning-state-action.png" width="350" height="auto" />

(Source: [baeldung, 2021](https://www.baeldung.com/cs/epsilon-greedy-q-learning) - _The idea of an action transitioning to the next state and its relevant reward_)

The **q-function** (also known as the **state-action value function**) determines how good it is for an agent to take any action in a state

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}q_{\pi}(s, a) \color{White} = E_{\pi}\left[G_t | s_t=s, a_t=a\right] = E_{\pi}\left[\sum_{k=0}^{\infty} {\gamma}^t r_{t+k+1} | s_t = s, a_t = a\right]" /><br>

This gives us the value of performing action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> in a state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s"/> with policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" />.


### [Bellman Equation](https://www.cs.cmu.edu/~mgormley/courses/10601-s17/slides/lecture26-ri.pdf)

<img src="https://storage.googleapis.com/algodailyrandomassets/curriculum/dynamic-programming/dp1.png" width="400" height="auto" />

<img src="https://storage.googleapis.com/algodailyrandomassets/curriculum/dynamic-programming/dp3.png" width="400" height="auto" />

(source: [algodaily.com, n.d.](https://algodaily.com/lessons/memoization-in-dynamic-programming))

[Dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming) (DP) is an algorithmic technique for solving an optimization problem by breaking it down into simpler subproblems and then solving these sub-problems recursively (e.g. fibonacci where `fib(n) = fib(n-1) + fib(n-2), for n > 1`).

The Bellman equation is a mathematical optimization method associated with DP that expresses a recursive relationship between the values of the states, that is the value of being in state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" /> in addition to being in the state we might transition into <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s^{'}"/>. This relationship allows us to form updated rules to approximate the later state-value and state-action function of the MDP.

<img src="https://s3-ap-south-1.amazonaws.com/av-blog-media/wp-content/uploads/2018/09/im_13.png" width="200" height="auto" />

(Source: [Yash Bonde, 2019](https://yashbonde.github.io/blogs/bartosutton/chap3.html) - _State-value function representation_)

The Bellman equation for the **state-value function** is represented as such,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}v_{\pi}(s) \color{White} := \sum_{a \in A} \pi(a|s) \sum_{s^{'} \in S} \rho_{(s,s^{'})}^a \left[ R(s,a,s^{'}) + \gamma v_{\pi}(s^{'}) \right]" /><br>

<img src="https://lilianweng.github.io/lil-log/assets/images/bellman_equation.png" width="300" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/02/19/a-long-peek-into-reinforcement-learning.html) - _State-action function representation_)

The Bellman equation for the **state-action function** is represented as such,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}q_{\pi}(s,a) \color{White} := \sum_{s^{'} \in S} \rho_{(s,s^{'})}^a  \left[  R(s,a,s^{'}) + \gamma \sum_{a^{'} \in A} \pi(a^{'}|s) q_{\pi}(s^{'}, a^{'}) \right]" /><br>

Seeing the above diagram, we can see the relations between <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi}(s)" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{\pi}(s,a)" />,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}q_{\pi}(s,a) \color{White} := \sum_{s^{'} \in S} \rho_{(s,s^{'})}^a  \left[  R(s,a,s^{'}) + \gamma \color{Orange}v_{\pi}(s^{'}) \color{White}\right]" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}v_{\pi}(s) \color{White} := \sum_{a \in A} \pi(a|s) \color{Orange}q_{\pi}(s,a)" /><br>


## Finding the Optimal Function

<img src="https://yashbonde.github.io/blogs/bartosutton/assets/modified_backup.png" width="400" height="auto" />

(Source: [Yash Bonde, 2019](https://yashbonde.github.io/blogs/bartosutton/chap3.html) - _Backup diagrams. Left is state-value function, Right is the state-action function. With <img src="https://latex.codecogs.com/svg.latex?\large\color{White}r = R(s,a,s^{'})" />_)

<img src="https://miro.medium.com/max/2624/1*udhphWhqjadT-osAQhL6AQ.png" width="400" height="auto" />

(Source: [Aditya Rastogi, 2019](https://towardsdatascience.com/elucidating-policy-iteration-in-reinforcement-learning-jacks-car-rental-problem-d41b34c8aec7))

The general idea is to find the optimal policy such that,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{*}(s) := max_{(\pi)}\{v_{\pi}(s)\} = v_{\pi_{*}}(s),\ \ \forall s \in S" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{*}(s,a) := max_{(\pi)}\{q_{\pi}(s,a)\} = q_{\pi_{*}}(s, a)\ \ \forall s \in S, \forall a \in A" /><br>

### Implementations and Approaches

Here's the general overview of what each approaches aims to achieve,

1. Given policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" />, what are <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi}(s)" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{\pi}(s,a)" />?

2. Given policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" />, can we create another policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi^{'}" /> such that <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi^{'} \geq \pi" /> where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi^{'}}(s) \geq v_{\pi}(s)\ \forall s \in S" />?

3. How can we find the optimal policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi_{*}" />?

#### Types of policies

- **Deterministic**: For every state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" /> there is a clear action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> take the agent can take (e.g. we know for 100% that action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> will be taken from state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" />).
    - One example is <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi(s) = a,\ s \in S, a \in A" />.

- **Stochastic**: For every state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" />, there is no clear defined action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" />, and actions taken are in a form of probability distribution (e.g. 70% chance of action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_i" /> instead of 20% <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_j" /> and 10% <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_k" />.
    - One example is <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi(s|a) = a,\ s \in S, a \in A" />.

#### Types of approaches

<img src="https://www.researchgate.net/publication/295192403/figure/fig1/AS:339916694278146@1458053863909/Model-free-and-model-based-learning.png" width="500" height="auto" />

(Source: [George Christopoulos et., 2017](https://www.researchgate.net/publication/295192403_Toward_an_Understanding_of_Dynamic_Moral_Decision_Making_Model-Free_and_Model-Based_Learning))

<img src="https://qph.fs.quoracdn.net/main-qimg-8391ec908048aceeefcce6dd07bf3d81" width="300" height="auto">

(Source: [Sadid Hasan, 2018](https://www.quora.com/What-is-the-difference-between-model-based-and-model-free-reinforcement-learning))

The problem is that we don't know what the the model parameters such as the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\rho" /> and reward function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R(s,a,s^{'})" /> are, so the ways to approach it are,

- **Model-based** approach where it attempts to learn the model parameters and understand the environment to estimate the value function by iterating every state and action.
   - Examples are Policy Iteration and Value Iteration.

- **Model-free** approach where it attempts to estimate the best value function through experience based on rewards received for each state and action.
   - Examples are the Monte Carlo method and the Temporal Difference learning.

### [Policy Iteration](https://medium.com/@pesupavish/policy-iteration-easy-example-d3fd1eb98c6c)

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/optimal-policy-step1.png" width="400" height="auto" />

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/optimal-policy-final-result.png" width="350" height="auto" />

(Source: [Barnabás Póczos, Carnigie Mellon, 2017](https://www.cs.cmu.edu/~mgormley/courses/10601-s17/slides/lecture26-ri.pdf) _Scenario for 4 states (A,B,C,D) and 2 actions (1,2), where policies are to choose only action 1, 2 or mixed_)

The general idea can be summed up as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi_n(s) := argmax_{(a \in A)}(E[R(s,a,s^{'}) + \gamma v(s^{'})]),\ \pi_n(s) \geq \pi_{n+1}(s),\ \forall s \in S" /><br>

The algorithm works as such,

1. Set the initial parameters (e.g. discount factor, convergent value).
2. Start with a new policy matrix.
3. Find the optimal state-value matrix for each state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\forall s \in S"/>,
    1. Obtain the state-value matrix that can be derived from all actions taken <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_c(s) = \sum_{a \in A} \pi(a|s) q(s,a)"/>.
    2. Update the delta if the difference between the prior value (e.g. <img src="https://latex.codecogs.com/svg.latex?\large\color{White}|v_c(s) - v(s)|"/>) is greater than the existing delta.
    3. Tabulate the state-value matrix for the particular state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v(s) = v_c(s)"/>.
    4. Check if delta has converged to convergent value (e.g. `delta > convergent value`).
       - Repeat **Step 3** if not convergent.
4. Find the optimal policy for each state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\forall s \in S"/> to compare if similar,
    1. Obtain the maximum state-action matrix that can be derived from all actions taken <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{max}(s, \forall a \in A)"/>.
    2. Check <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi(s) = q_{max}(s, \forall a \in A)"/>,
       - Repeat **Step 4** if not convergent (e.g. does not match the maximized state-action matrix for state and action).
5. Return the policy and the state-value matrix.


### [Value iteration](https://towardsdatascience.com/the-value-iteration-algorithm-4714f113f7c5)

The general idea can be summed up as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{*}(s) := argmax_{(a \in A)}\left(\sum_{s^{'} \in S} \rho_{(s,s^{'})}^a \left[ R(s,a,s^{'}) + \gamma v_{*}(s^{'}) \right]\right),\ \forall s \in S" /><br>

Notice it can be written as such too,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{*}(s) = argmax_{(a \in A)}(q_{*}(s,a)),\ \forall s \in S" /><br>

The algorithm works as such,

1. Set the initial parameters (e.g. discount factor, convergent value).
2. Start with a new state-value matrix.
3. Find the optimal state-action matrix for each state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\forall s \in S"/>,
    1. Obtain the maximum state-action matrix that can be derived from all actions taken <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{max}(s, \forall a \in A)"/>.
    2. Update the delta if the difference between the prior value (e.g. <img src="https://latex.codecogs.com/svg.latex?\large\color{White}|q_{max}(s, \forall a \in A) - v(s)|"/>) is greater than the existing delta.
    3. Tabulate the state-value matrix for the particular state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s"/>.
4. Check if delta has converged to convergent value (e.g. `delta > convergent value`).
    - Repeat **Step 3** if not convergent.
5. Obtain the policy from the state-value matrix and return state-value matrix.


### [Monte Carlo method (MC)](https://towardsdatascience.com/introduction-to-reinforcement-learning-rl-part-5-monte-carlo-methods-25067003bb0f)

<img src="https://machinelearningmastery.com/wp-content/uploads/2019/08/Histogram-Plots-of-Differently-Sized-Monte-Carlo-Samples-from-the-Target-Function.png" width="300" height="auto" />

(Source: [Jason Brownlee, 2019](https://machinelearningmastery.com/monte-carlo-sampling-for-probability/) - _Example of Monte Carlo sampling for the value function probability distribution_)

<img src="https://miro.medium.com/max/1400/1*lvKgrZWmJJx5hptGx-VghA.png" width="400" height="auto" />

(Source: [Sagi Shaier, 2020](https://towardsdatascience.com/introduction-to-reinforcement-learning-rl-part-5-monte-carlo-methods-25067003bb0f) - _Example of a first-visit MC_)

Monte-Carlo methods (or experiments) are algorithms that rely on repeated random sampling to obtain numerical results, which underlying concept is to use randomness to solve problems that might be deterministic in principle. It estimates the value function for a policy by sampling returns till <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> times (until terminal state) and averaging it by <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" />.

The general idea can be summed up as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}q(s,a) := \frac{R_t(s,a)}{N_t(s,a)},\ \exists s \in, \exists a \in A"/><br>

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N_t(s,a)" /> is the bin count of steps for state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s"/> and action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> at step <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t" />.

The reward function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_t(s,a)" /> is the summation of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}G_t" /> for state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s"/> and action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> at each step <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t" />.


### [Temporal Difference](https://towardsdatascience.com/intro-to-reinforcement-learning-temporal-difference-learning-sarsa-vs-q-learning-8b4184bb4978)

<img src="https://lilianweng.github.io/lil-log/assets/images/TD_MC_DP_backups.png" width="650" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/02/19/a-long-peek-into-reinforcement-learning.html) - _Distinct differences between MC and TD approach where one needs to reach terminal to generate an estimate, and the dynamic programming a show of a model-based approach_)

Estimates the value function for a policy by learning from past <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> episodes of experience (is able to learn from incomplete episodes) and need not track the episode up to termination (e.g. estimating from short-term differences). During each episode, it explores or exploits randomly through the environment until it reaches the terminal state.

The general idea can be summed up as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}v(s) := v(s) + \alpha (r + \gamma v(s^{'}) - v(s)),\ \exists s \in S" /><br>


#### [Q-learning](https://en.wikipedia.org/wiki/Q-learning)

The most commonly used version is Q-Learning, which seeks to optimise the state-action function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q(s, \forall a \in A)\ \forall s \in S"/> instead of the state-value function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v(s)\ \forall s \in S"/> though several experiential episodes.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}q(s,a) := (1 - \alpha) q(s, a) + \alpha (r + \gamma q_{max}(s^{'})),\ \exists s \in S, \exists a \in A" /><br>

Once the algorithm reaches the terminal state, the episode ends. A new episode starts again until it completes all episodes. This allows the agent to learn the expected <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q(s,a)" /> matrix.

As for the parameters, they are affected by,

- Learning Rate (<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\gamma" />): Determines the extent to newly acquired information overrides old information. `0` means the agent learns nothing, and `1` makes the agent consider only the most recent information.

- Discount Factor (<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\alpha" />): Determines the importance of future rewards. `0` makes the agent only consider current rewards (short-sighted), approaching `1` makes it strive for long-term high reward.


## Exploration-Exploitation Dilemma

<img src="https://lilianweng.github.io/lil-log/assets/images/exploration_vs_exploitation.png" width="300" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/01/23/the-multi-armed-bandit-problem-and-its-solutions.html) - _Example of exploration vs exploitation_)

> _Your favorite restaurant is right around the corner, and if you go there every day, you would be confident of what you will get but miss the chances of discovering an even better option. If you try new places all the time, very likely you are gonna have to eat unpleasant food from time to time. Similarly, online advisors try to balance between the known most attractive ads and the new ads that might be even more successful._

The Exploration-Exploitation dilemma is a general problem that is encountered in most of the data-driven decision-making process when there exists some kind of feedback loop between data gathering and decisions making.

One famous example is the multi-armed bandit problem.

### [Multi-Armed Bandit Problem](https://en.wikipedia.org/wiki/Multi-armed_bandit)

<img src="https://lilianweng.github.io/lil-log/assets/images/bern_bandit.png" width="350" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/01/23/the-multi-armed-bandit-problem-and-its-solutions.html))

This is a classic problem that well demonstrates the exploration vs exploitation dilemma. Imagine you are in a casino facing multiple slot machines and each is configured with an unknown probability of how likely you can get a reward at one play.

Then, what is the best strategy to achieve the highest long-term rewards?

These are the strategies you can try,

- No exploration: Might miss out on good opportunities.
- Exploration at random: Might not necessarily yield best results
- Balanced: Explore smartly with preference to uncertainty

There are several methods to create the balance,

- ε-Greedy Algorithm
- Upper Confidence Bounds
- Thompson Sampling


## ε-Greedy

<img src="https://www.oreilly.com/library/view/hands-on-reinforcement-learning/9781788836524/assets/9ae532cc-2655-4fd0-bcd2-545afc27a1df.png" width="250" height="auto" />

(Source: [oreilly.com, n.d.](https://www.oreilly.com/library/view/hands-on-reinforcement-learning/9781788836524/0c14fb24-1926-4cc3-8bf6-818cae23bde2.xhtml))

The action selection takes the best action most of the time.

During action selection, it can be summarised as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}a^{'} = \begin{cases}argmax_{(a)}(Q(s,a)),& \tau^{*} \geq \epsilon\\a^{*}, & \tau^{*} < \epsilon\end{cases}" /><br>

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}0 \geq \tau^{*} \geq 1" /> is a randomized value for each step taken, and 
<img src="https://latex.codecogs.com/svg.latex?\large\color{White}a^{*}, a \in A,\ a^{*} \neq a" /> a randomized action.

When tabulating the policy it becomes,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi(a|s) = \begin{cases}1 - \epsilon + \frac{\epsilon}{|A|},& a = a^{*}\\ \frac{\epsilon}{|A|}, & a \neq a^{*} < \epsilon\end{cases}" /><br>


### Softmax version

For the softmax version, the action selection process is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}a^{'} = argmax_{(a \in A)}\left(\frac{e^{\frac{q(s, a)}{\tau}}}{\sum_{b \in A} e^{\frac{q(s, b)}{\tau}}}\right)" /><br>

Where it iterates through all available actions <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a \in A" /> in the current state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" />. 


## Upper-Confidence Bound

<img src="https://media.geeksforgeeks.org/wp-content/uploads/20200126022459/Screenshot-2020-01-26-at-2.24.37-AM.png" width="400" height="auto" />

(Source: [samishawl, 2020](https://www.geeksforgeeks.org/upper-confidence-bound-algorithm-in-reinforcement-learning/))

The action selection uses uncertainty in the state-action value estimates for balancing exploration and exploitation. The brackets in the above diagram represent the confidence interval which says how confident that the actual state-action value of action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a"/> lies somewhere in that region.

The lower bracket is the lower bound, and the upper bracket the upper bound. The region in-between these brackets is the confidence interval which represents the uncertainty in the estimates. If the region is small, it indicates higher certainty that the actual value of action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> is near the estimated value. If the region is large, it could create uncertainty that the value of action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a"/> is near the estimated value.

From the above diagram, the UCB picked <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Q(a)" /> despite <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Q(b)" />'s smaller region, as it has the highest upper bound. However, over time, the UCB explores to reduce uncertainty and eventually obtains greater reward on average than other algorithms.

<img src="https://media.geeksforgeeks.org/wp-content/uploads/20200126015702/Screenshot-2020-01-26-at-1.56.32-AM.png" width="400" height="auto" />

(Source: [samishawl, 2020](https://www.geeksforgeeks.org/upper-confidence-bound-algorithm-in-reinforcement-learning/))

The action selection can be summarized like this,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}a^{'} = argmax_{(a \in A)}\left(\frac{R_t(s,a)}{N_t(s,a)} + c\sqrt[2]{\frac{ln(t)}{N_t(s,a)}}\right)" /> 

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}c" /> is a constant parameter where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}c > 0" />.


## Thompson Sampling

<img src="https://miro.medium.com/max/1584/1*3RH_JSGiqdzbZiJq-4hBcQ.png" width="400" height="auto" />

(Source: [Steve Roberts, 2020](https://towardsdatascience.com/thompson-sampling-fc28817eacb8?gi=7213f5ca8250))

Thompon sampling starts with all actions having a distribution of the probability of success (e.g. [beta distribution](https://en.wikipedia.org/wiki/Beta_distribution)). Then an observation is obtained from each action and based on the reward obtain, a new distribution is generated with a probability of success for each slot machine. Further observations based on prior probabilities eventually make up a successful distribution associated with it.

In summary,

1. For each <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a \in A" />, create a distribution where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X \sim Beta(N_t(R_1), N_t(R_0))" />, where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_0" /> represents that there is no reward and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_1" /> represents there is.
2. Take several random <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> sampling from each action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" />, and depending if it results in success or failure, update the distribution accordingly.
3. The highest sample is the selected <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" />.