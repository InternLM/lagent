import warnings

from lagent.agents import Agent


def test_default_checkpoint_restores_parent_and_child_memory():
    agent = Agent()
    agent.child = Agent()
    agent.update_memory('question')
    agent.child.update_memory('observation')
    agent.update_memory('independent run', session_id='other')

    checkpoint = agent.state_dict()
    assert checkpoint == agent.state_dict(session_id=0)
    agent.update_memory('later turn')
    agent.child.update_memory('later observation')
    agent.load_state_dict(checkpoint)

    assert [m.content for m in agent.memory.get_memory()] == ['question']
    assert [m.content for m in agent.child.memory.get_memory()] == ['observation']
    assert [m.content for m in agent.memory.get_memory('other')] == ['independent run']


def test_explicit_none_remains_a_separate_session():
    agent = Agent()
    agent.update_memory('default')
    agent.update_memory('explicit', session_id=None)

    checkpoint = agent.state_dict(session_id=None)
    agent.update_memory('later turn', session_id=None)
    agent.load_state_dict(checkpoint, session_id=None)

    assert [m.content for m in agent.memory.get_memory(None)] == ['explicit']
    assert [m.content for m in agent.memory.get_memory()] == ['default']


def test_loading_a_named_session_looks_up_only_that_session():
    agent = Agent()
    agent.update_memory('step', session_id='run')
    checkpoint = agent.state_dict(session_id='run')
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        agent.load_state_dict(checkpoint, session_id='run')
