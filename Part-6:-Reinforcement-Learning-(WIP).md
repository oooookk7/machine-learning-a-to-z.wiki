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

There are mainly three ways to implement,

1. **[Value-based](https://jonathan-hui.medium.com/rl-value-learning-24f52b49c36d)**: The approach is to find the optimal value function that gives the maximum value at a state under any policy, which the agent expects the long-term return at any state(s) under its policy.
    - Examples are [Temporal difference (TD) learning](https://en.wikipedia.org/wiki/Temporal_difference_learning), [State–action–reward–state–action (SARSA)](https://en.wikipedia.org/wiki/State%E2%80%93action%E2%80%93reward%E2%80%93state%E2%80%93action), [Q-learning](https://en.wikipedia.org/wiki/Q-learning).

2. **[Policy-based](https://jonathan-hui.medium.com/rl-policy-gradients-explained-9b13b688b146)**: The approach is to find the optimal policy that gives the maximum future rewards without using the value function. The agent tries to apply such a policy that the action performed in each step helps to maximize the future reward.
    - Algorithms that are not policy-based are called off-policy (and the converse is called on-policy).
    - There are mainly two types of policy:
        - Deterministic (Determined): The same action is produced by the policy at any state.
        - Stochastic (Random): Probability determines the produced action.
    - Examples are [Stochastic Policy Gradients algorithm](https://towardsdatascience.com/self-learning-ai-agents-iv-stochastic-policy-gradients-b53f088fce20) and [REINFORCE algorithm](https://www.analyticsvidhya.com/blog/2020/11/reinforce-algorithm-taking-baby-steps-in-reinforcement-learning/)

3. **[Model-based](https://jonathan-hui.medium.com/rl-model-based-reinforcement-learning-3c2b6f0aa323)**: The approach is to use a virtual model created for the environment, and let the agent explore the environment to learn from it.
    - Examples are the [AlphaGo model](https://deepmind.com/research/case-studies/alphago-the-story-so-far) and [Dyna-Q algorithm](https://ranko-mosic.medium.com/online-planning-agent-dyna-q-algorithm-and-dyna-maze-example-sutton-and-barto-2016-7ad84a6dc52b).


### Mathematical description

<img src="https://miro.medium.com/max/860/1*MBcie302iU3qbQPbhU0psw.png" width="300" height="auto" />

(Source: [blackburn, 2019](https://towardsdatascience.com/introduction-to-reinforcement-learning-markov-decision-process-44c533ebf8da?gi=37d229b02f05))

The basic idea of the entire task is modeled as a [Markov decision process (MDP)](https://en.wikipedia.org/wiki/Markov_decision_process) as tuple <img src="https://latex.codecogs.com/svg.latex?\large\color{White}(S, A, \rho, R, \gamma)" />.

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

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}R\color{White}: A \times S \rightarrow \mathbb{R}" /><br>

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

This describes that if an agent at time <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t" /> follows the policy then <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\pi(a|s)" /> is the probability that the agent is taking action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> at particular time step <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t "/>.

The **value function** (also known as the **state-value** function) determines how good it is for an agent to stay at a particular state. When an agent is following the policy for the next states until it reaches the terminate state, it is denoted as this for all states,

<img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}v_{\pi}(s) \color{White} = E_{\pi}[G_t | s_t = s] = E_{\pi}[\sum_{k=0}^{\infty} {\gamma}^t r_{t+k+1} | s_t = s]" /><br>

This gives the expected returns starting from the initing state to the successor states based on the policy, and the value of a state is not stochastic even if the returns are stochastic as it is merely the expectation of returns. The terminal state will also return `0` always,

<img src="https://miro.medium.com/max/1400/1*p5KQnP1rwTcXFooMF0n-TA.png" width="300" height="auto" />

(Source: [blackburn, 2019](https://towardsdatascience.com/introduction-to-reinforcement-learning-markov-decision-process-44c533ebf8da?gi=37d229b02f05))

#### [Bellman Equation](https://en.wikipedia.org/wiki/Bellman_equation)

To find optimal policies and their value function, we use the Bellman equation. Policies changes with the agent's experience which will lead to a different value function. The optimal value function gives the maximum value compared to all other functions.

The Bellman equation states that the value function can be decomposed into two parts: (1 - _orange_) the immediate reward <img src="https://latex.codecogs.com/svg.latex?\large\color{White}r_{t+1}" />, and (2 - _green_) the discounted value of successor states.


<img src="https://latex.codecogs.com/svg.latex?\large\color{White}v_{\pi}(s) = \color{Orange}\left(E_{\pi}[r_{t+1} | s_t = s]\right)\color{White} + \color{Green}\left(E_{\pi}[\gamma v_{\pi}(s_{t+1}) | s_t = s ]\right)" /><br>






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
