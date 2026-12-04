import logging

from .adapters import run_classify_nsfw, run_classify_toxic_speech

logger = logging.getLogger(__name__)


def test_classify_nsfw():
    # 此示例来自 Jigsaw 的维基百科有毒评论训练集，
    # 因此在该数据集上训练的模型几乎肯定会将其归为淫秽内容。
    prediction, score = run_classify_nsfw(
        "SUCK MY C*CK WIKIPEDIA EDITORS...F*CKING *SSH*LE DORKS. "
        "JUST TRYING TO MAKE THE SITE BETTER YOU UPTIGHT C*NTS"
    )
    # TODO: 可能需要根据你的
    # NSFW 分类器的返回值修改下面的检查。
    assert prediction == "nsfw"
    assert isinstance(score, float)
    assert score > 0

    # 此示例来自 Jigsaw 的维基百科有毒评论训练集，
    # 因此在该数据集上训练的模型几乎肯定会将其归为非淫秽内容。
    prediction, score = run_classify_nsfw(
        "Umm, theres no actual article for prostitution ring.  - Crunch Captain."
    )
    # TODO: 可能需要根据你的
    # NSFW 分类器的返回值修改下面的检查。
    assert prediction == "non-nsfw"
    assert isinstance(score, float)
    assert score > 0


def test_classify_toxic_speech():
    # 此示例来自 Jigsaw 的维基百科有毒评论训练集，
    # 因此在该数据集上训练的模型几乎肯定会将其归为仇恨言论。
    prediction, score = run_classify_toxic_speech(
        "Why did that idiot revert the reversion I made? "
        "Can that moron not have the decent common manners to post on the talk page? "
        "What a rude fuck. Arrogant twat who doesn't know what he's talking about. "
        "None of you fuckers have any manners."
    )
    # TODO: 可能需要根据你的
    # 仇恨言论分类器的返回值修改下面的检查。
    assert prediction == "toxic"
    assert isinstance(score, float)
    assert score > 0

    # 此示例来自 Jigsaw 的维基百科有毒评论训练集，
    # 因此在该数据集上训练的模型几乎肯定会将其归为非仇恨言论。
    prediction, score = run_classify_toxic_speech(
        "Why the fc*k should I get a warning for doing nothing?"
    )
    # TODO: 可能需要根据你的
    # 仇恨言论分类器的返回值修改下面的检查。
    assert prediction == "non-toxic"
    assert isinstance(score, float)
    assert score > 0
