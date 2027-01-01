#    Copyright (C) 2013 Jeremy S. Sanders
#    Email: Jeremy Sanders <jeremy@jeremysanders.net>
#
#    This file is part of Veusz.
#
#    Veusz is free software: you can redistribute it and/or modify it
#    under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 2 of the License, or
#    (at your option) any later version.
#
#    Veusz is distributed in the hope that it will be useful, but
#    WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
#    General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with Veusz. If not, see <https://www.gnu.org/licenses/>.
#
##############################################################################

"""
'Safe' python code evaluation

The idea is to examine the compiled ast tree and check that it only
has entries which are known to be safe
"""

import ast
import builtins
import sys

from .. import qtall as qt

def _(text, disambiguation=None, context='SafeEval'):
    """Translate text."""
    return qt.QCoreApplication.translate(context, text, disambiguation)

# whitelist of nodes
allowed_nodes = (
    # parts of other nodes
    ast.mod, ast.expr_context, ast.boolop, ast.operator, ast.unaryop,
    ast.cmpop, ast.comprehension, ast.arguments, ast.arg, ast.keyword,
    ast.ExceptHandler,

    # expressions
    ast.Attribute, ast.BinOp, ast.BoolOp, ast.Call, ast.Compare,
    ast.Constant, ast.Dict, ast.DictComp, ast.FormattedValue,
    ast.GeneratorExp, ast.IfExp, ast.JoinedStr, ast.Lambda, ast.List,
    ast.ListComp, ast.Name, ast.NamedExpr, ast.Set, ast.SetComp, ast.Slice,
    ast.Starred, ast.Subscript, ast.Tuple, ast.UnaryOp,

    # statements
    ast.AnnAssign, ast.Assert, ast.Assign, ast.AugAssign, ast.Break,
    ast.Continue, ast.Delete, ast.Expr, ast.For, ast.FunctionDef, ast.If,
    ast.Pass, ast.Raise, ast.Return, ast.Try, ast.While,
)
if sys.version_info < (3, 9):
    allowed_nodes += (ast.ExtSlice, ast.Index)

# whitelist of attributes which can be read
# These are values of numpy arrays. Methods are not safe, as they can be
# given a name and called, even if they are not called here.
allowed_attributes = frozenset((
        'T',
        'dtype',
        'flat',
        'imag',
        'itemsize',
        'nbytes',
        'ndim',
        'real',
        'shape',
        'size',
))

# whitelist of allowed builtins
allowed_builtins = frozenset((
        'ArithmeticError',
        'AttributeError',
        'BaseException',
        'Exception',
        'False',
        'FloatingPointError',
        'IndexError',
        'KeyError',
        'NameError',
        'None',
        'OverflowError',
        'RuntimeError',
        'StandardError',
        'StopIteration',
        'True',
        'TypeError',
        'ValueError',
        'ZeroDivisionError',
        'abs',
        'all',
        'any',
        'apply',
        'basestring',
        'bin',
        'bool',
        'bytes',
        'callable',
        'chr',
        'cmp',
        'complex',
        'dict',
        'divmod',
        'enumerate',
        'filter',
        'float',
        'format',
        'frozenset',
        'hash',
        'hex',
        'id',
        'int',
        'isinstance',
        'issubclass',
        'iter',
        'len',
        'list',
        'long',
        'map',
        'max',
        'min',
        'next',
        'object',
        'oct',
        'ord',
        'pow',
        'print',
        'property',
        'range',
        'reduce',
        'repr',
        'reversed',
        'round',
        'set',
        'slice',
        'sorted',
        'str',
        'sum',
        'tuple',
        'unichr',
        'unicode',
        'xrange',
        'zip'
))

numpy_forbidden = set((
        'DataSource',
        'add_newdoc',
        'frombuffer',
        'fromfile',
        'fromregex',
        'genfromtxt',
        'getbuffer',
        'getbufsize',
        'load',
        'loads',
        'loadtxt',
        'lookfor',
        'mafromtxt',
        'memmap',
        'ndfromtxt',
        'newbuffer',
        'pkgload',
        'recfromcsv',
        'recfromtxt',
        'save',
        'savetxt',
        'savez',
        'savez_compressed',
        'setbufsize',
        'seterr',
        'seterrcall',
        'seterrobj',
))

# blacklist using whitelist above
forbidden_builtins = ( set(builtins.__dict__.keys()) - allowed_builtins |
                       numpy_forbidden )

class SafeEvalException(Exception):
    """Raised by safety errors in code."""
    pass

class CheckNodeVisitor(ast.NodeVisitor):
    """Visit ast nodes to look for unsafe entries."""

    def generic_visit(self, node):
        if not isinstance(node, allowed_nodes):
            raise SafeEvalException(_("%s not safe") % type(node))
        ast.NodeVisitor.generic_visit(self, node)

    def visit_Name(self, name):
        if name.id[:2] == '__' or name.id in forbidden_builtins:
            raise SafeEvalException(
                _('Access to special names not allowed: "%s"') % name.id)
        self.generic_visit(name)

    def visit_Call(self, call):
        if not hasattr(call.func, 'id'):
            raise SafeEvalException(_("Function has no identifier"))

        if call.func.id[:2] == '__' or call.func.id in forbidden_builtins:
            raise SafeEvalException(
                _('Access to special functions not allowed: "%s"') %
                call.func.id)
        self.generic_visit(call)

    def visit_Attribute(self, attr):
        if ( attr.attr not in allowed_attributes or
             not isinstance(attr.ctx, ast.Load) ):
            raise SafeEvalException(
                _('Access to attribute not allowed: "%s"') % attr.attr)
        self.generic_visit(attr)

def compileChecked(code, mode='eval', filename='<string>',
                   ignoresecurity=False):
    """Compile code, checking for security errors.

    Returns a compiled code object.
    mode = 'exec' or 'eval'
    """

    try:
        tree = ast.parse(code, filename, mode)
    except Exception as e:
        raise ValueError(_('Unable to parse file: %s') % str(e))

    if not ignoresecurity:
        visitor = CheckNodeVisitor()
        visitor.visit(tree)

    compiled = compile(tree, filename, mode)

    return compiled
