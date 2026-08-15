"""
Long-term memory subpackage: prompt instructions (instructions), file storage (store),
on-demand recall (recall), and background extraction + dream consolidation (background).

Import from the submodules directly (memory.store / memory.recall / ...). This __init__
deliberately re-exports nothing: store is the lowest-level module, depended on by even
permissions and agent.core, so re-exporting background here could form a circular import
through them.
"""
