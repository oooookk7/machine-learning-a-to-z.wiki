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

<img src="https://lilianweng.github.io/lil-log/assets/images/RL_algorithm_categorization.png" width="400" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/02/19/a-long-peek-into-reinforcement-learning.html))

There are mainly three ways to implement,

1. **[Value-based](https://jonathan-hui.medium.com/rl-value-learning-24f52b49c36d)**: The approach is to find the optimal value function that gives the maximum value at a state under any policy, which the agent expects the long-term return at any state(s) under its policy.

2. **[Policy-based](https://jonathan-hui.medium.com/rl-policy-gradients-explained-9b13b688b146)**: The approach is to find the optimal policy that gives the maximum future rewards without using the value function. The agent tries to apply such a policy that the action performed in each step helps to maximize the future reward.
    - Algorithms that are not policy-based are called off-policy (and the converse is called on-policy).
    - There are mainly two types of policy:
        - Deterministic (Determined): The same action is produced by the policy at any state.
        - Stochastic (Random): Probability determines the produced action.

3. **[Model-based](https://jonathan-hui.medium.com/rl-model-based-reinforcement-learning-3c2b6f0aa323)**: The approach is to use a virtual model created for the environment, and let the agent explore the environment to learn from it.


### [Markov decision process (MDP)](https://en.wikipedia.org/wiki/Markov_decision_process)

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

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}v_{\pi}(s) \color{White} = \sum_{a \in A} \pi(a|s) \sum_{s^{'} \in S} \rho_{(s,s^{'})}^a \left[ R(s,a,s^{'}) + \gamma v_{\pi}(s^{'}) \right]" /><br>

<img src="https://lilianweng.github.io/lil-log/assets/images/bellman_equation.png" width="300" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/02/19/a-long-peek-into-reinforcement-learning.html) - _State-action function representation_)

The Bellman equation for the **state-action function** is represented as such,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}q_{\pi}(s,a) \color{White} = \sum_{s^{'} \in S} \rho_{(s,s^{'})}^a  \left[  R(s,a,s^{'}) + \gamma \sum_{a^{'} \in A} \pi(a^{'}|s) q_{\pi}(s^{'}, a^{'}) \right]" /><br>

Seeing the above diagram, we can see the relations between <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi}(s)" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{\pi}(s,a)" />,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}q_{\pi}(s,a) \color{White} = \sum_{s^{'} \in S} \rho_{(s,s^{'})}^a  \left[  R(s,a,s^{'}) + \gamma \color{Orange}v_{\pi}(s^{'}) \color{White}\right]" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}v_{\pi}(s) \color{White} = \sum_{a \in A} \pi(a|s) \color{Orange}q_{\pi}(s,a)" /><br>


#### Idea behind finding the Optimal Policy

<img src="https://yashbonde.github.io/blogs/bartosutton/assets/modified_backup.png" width="400" height="auto" />

(Source: [Yash Bonde, 2019](https://yashbonde.github.io/blogs/bartosutton/chap3.html) - _Backup diagrams. Left is state-value function, Right is the state-action function. With <img src="https://latex.codecogs.com/svg.latex?\large\color{White}r = R(s,a,s^{'})" />_)

The goal is to find the optimal policy where ,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{*}(s) := max_{(\pi)}\{v_{\pi}(s)\} = v_{\pi_{*}}(s),\ \ \forall s \in S" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{*}(s,a) := max_{(\pi)}\{q_{\pi}(s,a)\} = q_{\pi_{*}}(s, a)\ \ \forall s \in S, \forall a \in A" /><br>

The idea behind finding the optimal policy is in this iterative step where,

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/optimal-policy-step1.png" width="500" height="auto" />

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/optimal-policy-final-result.png" width="350" height="auto" />

(Source: [Barnabás Póczos, Carnigie Mellon, 2017](https://www.cs.cmu.edu/~mgormley/courses/10601-s17/slides/lecture26-ri.pdf) _Scenario for 4 states (A,B,C,D) and 2 actions (1,2), where policies are to choose only action 1, 2 or mixed_)

### Implementations and Approaches

Here's the general overview of what each approaches aims to achieve,

1. Given policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" />, what are <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi}(s)" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{\pi}(s,a)" />?

2. Given policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" />, can we create another policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi^{'}" /> such that <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi^{'} \geq \pi" /> where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi^{'}}(s) \geq v_{\pi}(s)\ \forall s \in S" />?

3. How can we find the optimal policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi_{*}" />?

#### Types of policies

<img src="https://machinelearningmastery.com/wp-content/uploads/2019/08/Histogram-Plots-of-Differently-Sized-Monte-Carlo-Samples-from-the-Target-Function.png" width="300" height="auto" />

(Source: [Jason Brownlee, 2019](https://machinelearningmastery.com/monte-carlo-sampling-for-probability/) - _Example of Monte Carlo sampling for the value function probability distribution_)

- **Deterministic**: For every state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" /> there is a clear action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> take the agent can take (e.g. we know for 100% that action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> will be taken from state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" />).
- **Stochastic**: For every state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" />, there is no clear defined action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" />, and actions taken are in a form of probability distribution (e.g. 70% chance of action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_i" /> instead of 20% <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_j" /> and 10% <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_k" />.


#### Types of approaches


<img src="https://lilianweng.github.io/lil-log/assets/images/TD_MC_DP_backups.png" width="650" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/02/19/a-long-peek-into-reinforcement-learning.html) - _Distinct differences between MC and TD approach where one needs to reach terminal to generate estimate_)

- **Model-based** approaches, where parameters such as <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\rho" /> and reward function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R(s,a,s^{'})" /> are known (which means deterministic policy).

   - **[Policy Iteration](https://medium.com/@pesupavish/policy-iteration-easy-example-d3fd1eb98c6c)**: Finds the optimal policy from given states and actions through iterations.
      1. Starts with a random policy.
      2. Find the value function of that policy (policy evaluation step), where the value function is obtained using the Bellman operator.
      3. Find a new (improved) policy based on the previous value function.
      4. Repeat step until converges to optimal function.

   - **[Value iteration](https://towardsdatascience.com/the-value-iteration-algorithm-4714f113f7c5)**: Finds the optimal value function from given states and actions through iterations.
      1. Starts with a random value function.
      2. Find a new (improved) value function based on the previous value function.
      3. Repeat step until converges to optimal value function.
      4. Obtain optimal policy from value function using the Bellman operator.

- **Model-free** approaches, where parameters unlike the model-based ought to be known (which means stochastic policy).

   - **[Monte Carlo method (MC)](https://towardsdatascience.com/introduction-to-reinforcement-learning-rl-part-5-monte-carlo-methods-25067003bb0f)**: Estimates the value function (as a distribution) for a policy by sampling returns till <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> times (until terminal state) and averaging it by <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" />.

   - **[Temporal Difference](https://medium.com/@violante.andre/simple-reinforcement-learning-temporal-difference-learning-e883ea0d65b0)**: Estimates the value function (as a distribution) for a policy by learning from past episodes of experience (is able to learn from incomplete episodes) and need not track the episode up to termination (e.g. estimating from short-term differences).









#### Greedy Policy

To create the greatest exploitation, the greedy policy can be implemented where the agent constantly performs the action that is believed to yield the highest expected reward but does not allow the agent to explore at all.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi(s,a) = \begin{cases}1, & if\ a = argmax_{(a)}(q(s,a)) \\ 0,& else \end{cases}" /><br>





Suppose there is some agent in state s and he moves this state to other state s'. How good is it for the robot to be in the state s


Suppose, there is a robot in some state (s) and then he moves from this state to some other state (s’). Now, the question is how good it was for the robot to be in the state(s). Using the Bellman equation, we can that it is the expectation of reward it got on leaving the state(s) plus the value of the state (s’) he moved to.




Let's define the state-value function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi}(s)" /> and action-value function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_{\pi}(s, a)" /> that helps to optimise the policy.

For the state-value function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi}(s)" />, it gives the long-term value of state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s" /> when following policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi" />,


Where the orange highlighted segment is the immediate reward and the green highlighted segment the discounted value of the succeeding state.






<img src="https://www.kdnuggets.com/images/reinforcement-learning-fig1-700.jpg" width="350" height="auto" />

(Source: [Shweta Bhatt, 2018](https://www.kdnuggets.com/2018/03/5-things-reinforcement-learning.html))


<img src="https://miro.medium.com/max/1502/1*ioi8f7jSzmpWzkSu-XwsJw.png" width="400" height="auto" />

(Source: [Bibek Chaudhary, 2018](https://medium.com/@bibekchaudhary/markov-decision-process-mdp-simplified-1ae44cf53cc1))


where we want to find an optimal policy <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi_{*}" /> such that (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_t = \pi_*(s_t)"/>),






## [Multi-Armed Bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit)



<img src="https://latex.codecogs.com/svg.latex?\large\color{White}k" />


## Upper-Confidence Bound

...


## Thompson Sampling

...


### Brief description

<img src="https://www.kdnuggets.com/images/reinforcement-learning-fig1-700.jpg" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/01/17073146/RL21.png" width="300" height="auto" />

(Source: [Shweta Bhatt, n.d.](https://www.kdnuggets.com/2018/03/5-things-reinforcement-learning.html))
(Source: [Faizan Shaikh, 2017](https://www.analyticsvidhya.com/blog/2017/01/introduction-to-reinforcement-learning-implementation/))

Take for example situation where a child is learning to walk. The first thing the child will do is to observe how their parent is walking (e.g. taking a step at a time in order to walk). Grasping this concept, the child tries to replicate that action, but soon he/she realizes that he/she has to stand up. So despite staggering and slipping, it is determined to get up. Then comes another challenge, where the task is to remain still, so it clutches to find support to manage to stay standing. Going back to the actual task, the child starts walking and has to keep many things in mind (e.g. balancing the body weight, deciding which foot to put next, etc.).

Now let's formalize the above example, where the **problem statement** is to walk, the child is the **agent** trying to manipulate the **environment** (the surface which the child walks) by taking **actions** (e.g. walking, standing, balancing), and he/she tries to go from **one state** (e.g. moving forward one step at a time) to get a **reward** (e.g. chocolate) if he/she accomplishes a submodule of the task (e.g. taking a couple of steps), and does not receive any reward if he/she fails to walk.

### Why does it differ from Supervised and Unsupervised learning?

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/01/12040633/ml_types.png" width="350" height="auto" />

(Source: [Faizan Shaikh, 2017](https://www.analyticsvidhya.com/blog/2017/01/introduction-to-reinforcement-learning-implementation/))

In supervised learning, there is an external "supervisor" who shares with the agent on who to complete the task, but for reinforcement learning, there are problems which are combinations of subtasks that the agent can perform to achieve the objective. Although there is a mapping between input and output, it differs as reinforcement learning provides a reward function that acts as feedback as opposed to supervised learning.

In unsupervised learning, there isn't a mapping from input to output, and the unsupervised learning algorithm objective is to find patterns in the data set, whereas reinforcement learning is about building a "knowledge graph" based on the constant feedback received from the reward function (positive or negative).

### Key Terms

<img src="https://www.researchgate.net/profile/Tobias-Sommer-2/publication/261441730/figure/fig4/AS:756978028646401@1557489034768/Illustration-of-risk-sensitive-Q-learning-cf-Algorithm-1-The-value-function-Qs-a.png" width="330" height="auto" />

(Source: [Tobias Sommer et., 2014](https://www.researchgate.net/figure/Illustration-of-risk-sensitive-Q-learning-cf-Algorithm-1-The-value-function-Qs-a_fig4_261441730) - _Example of TD learning_)

These are the key terms,

- **Agent**: Entity that perceives and explores the environment and acts upon it.

- **Environment**: Situation in which the agent is present or surrounded by and learns from.

- **Action**: Actions that are moves taken by the agent within the environment.

- **State**: Situation returned by the environment after each action taken by the agent.

- **Reward**: Feedback returned to the agent from the environment to evaluate the action of the agent. 

- **Policy**: Strategy applied by the agent for the next action based on the current state. It alone defines the behavior of the agent and can be a simple function, or a lookup table, or general computation as a search process.

- **Value**: Expected long-term return with discount factor opposed to the short-term reward. 

- **Value function**: Gives information about how good the situation and action are and how much reward an agent can expect. It is based on the remembered rewarded states taken and specifies the good state and action for the future. The value function depends on the reward, as without it there would be no value. The goal of estimating values is to achieve more rewards.

- **Q-Value**: Similar to Value but takes an additional parameter (e.g. current action).

- **Discount**: Extra factor to reduce long-term reward (e.g. if the agent is a robot, there could be a probability the robot is switched off, so the robot would be short-sighted and would not be able to optimize the sum reward but the discounted sum reward).

- **Model**: Mimics the behavior of the environment. Inferences can be made on how the environment will behave with the help of the model. If a state and an action are given, the model can predict the next state and reward. It is used for planning, to provide a way to take a course of action by considering all future situations before actually experiencing those situations. Note that all learnings do not necessarily approach with a model.
