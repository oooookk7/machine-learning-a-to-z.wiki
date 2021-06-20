## What is [Reinforcement Learning](https://en.wikipedia.org/wiki/Reinforcement_learning) in ML?

Reinforcement learning is learning what to do and map situations to actions that lead to the maximized numerical reward signal. The learner is not given an idea of the actions to take but instead "learns" to discover which action to take that yields the maximum reward. 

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


### Approaches in Implementation

There are mainly three ways to implement reinforcement-learning in ML, which are:

1. **[Value-based](https://jonathan-hui.medium.com/rl-value-learning-24f52b49c36d)**: The approach is to find the optimal value function that gives the maximum value at a state under any policy, which the agent expects the long-term return at any state(s) under its policy.
    - Examples are [Temporal difference (TD) learning](https://en.wikipedia.org/wiki/Temporal_difference_learning), [State–action–reward–state–action (SARSA)](https://en.wikipedia.org/wiki/State%E2%80%93action%E2%80%93reward%E2%80%93state%E2%80%93action), [Q-learning](https://en.wikipedia.org/wiki/Q-learning).

2. **[Policy-based](https://jonathan-hui.medium.com/rl-policy-gradients-explained-9b13b688b146)**: The approach is to find the optimal policy that gives the maximum future rewards without using the value function. The agent tries to apply such a policy that the action performed in each step helps to maximize the future reward. Learning algorithms that are not policy-based are called off-policy (the converse is on-policy).
    - There are mainly two types of policy:
        - Deterministic (Determined): The same action is produced by the policy at any state.
        - Stochastic (Random): Probability determines the produced action.
    - Examples are [Stochastic Policy Gradients algorithm](https://towardsdatascience.com/self-learning-ai-agents-iv-stochastic-policy-gradients-b53f088fce20) and [REINFORCE algorithm](https://www.analyticsvidhya.com/blog/2020/11/reinforce-algorithm-taking-baby-steps-in-reinforcement-learning/)

3. **[Model-based](https://jonathan-hui.medium.com/rl-model-based-reinforcement-learning-3c2b6f0aa323)**: The approach is to use a virtual model created for the environment, and let the agent explore the environment to learn it.
    - Examples are the [AlphaGo model](https://deepmind.com/research/case-studies/alphago-the-story-so-far) and [Dyna-Q algorithm](https://ranko-mosic.medium.com/online-planning-agent-dyna-q-algorithm-and-dyna-maze-example-sutton-and-barto-2016-7ad84a6dc52b).

## [Markov decision process (MDP)](https://en.wikipedia.org/wiki/Markov_decision_process)

<img src="https://miro.medium.com/max/1502/1*ioi8f7jSzmpWzkSu-XwsJw.png" width="400" height="auto" />

(Source: [Bibek Chaudhary, 2018](https://medium.com/@bibekchaudhary/markov-decision-process-mdp-simplified-1ae44cf53cc1))

The formal definition is a 4-tuple <img src="https://latex.codecogs.com/svg.latex?\large\color{White}(S, A, P_a, R_a)" /> where,

- <img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}S\color{White} = \{ s_1, s_2, ..., s_n \}" /> is the set of states.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}A\color{White} = \{ a_1, a_2, ...., a_m \}" /> is the set of actions, where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}A_{s_1}" /> is the set of actions that can be taken on state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_1" />.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}P_a(s_c, s_f)\color{White} = P[s_{t+1} = s_f | s_t = s_c, a_t = a]" /> is the probability that action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> at state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_c" /> at time <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t" /> will lead to state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_f" /> at time <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t+1" />.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}R_a(s_c, s_f)" /> is the immediate reward received after transitioning from state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_c" /> to state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_f" /> due to action <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" />.

Other terms to understand,

- <img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}\gamma" /> is the discount factor.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{Orange}\pi(s_c)" /> is the function that returns the action to be taken by the decision maker at state <img src="https://latex.codecogs.com/svg.latex?\large\color{White}s_c" />.



The goal in a Markov decision process is to find a good "policy" for the decision maker: a function {\displaystyle \pi }\pi  that specifies the action {\displaystyle \pi (s)}\pi(s) that the decision maker will choose when in state {\displaystyle s}s. Once a Markov decision process is combined with a policy in this way, this fixes the action for each state and the resulting combination behaves like a Markov chain (since the action chosen in state {\displaystyle s}s is completely determined by {\displaystyle \pi (s)}\pi(s) and {\displaystyle \Pr(s_{t+1}=s'\mid s_{t}=s,a_{t}=a)}{\displaystyle \Pr(s_{t+1}=s'\mid s_{t}=s,a_{t}=a)} reduces to {\displaystyle \Pr(s_{t+1}=s'\mid s_{t}=s)}{\displaystyle \Pr(s_{t+1}=s'\mid s_{t}=s)}, a Markov transition matrix).

The objective is to choose a policy {\displaystyle \pi }\pi  that will maximize some cumulative function of the random rewards, typically the expected discounted sum over a potentially infinite horizon:





## [Multi-Armed Bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit)



<img src="https://latex.codecogs.com/svg.latex?\large\color{White}k" />


## Upper-Confidence Bound

...


## Thompson Sampling

...