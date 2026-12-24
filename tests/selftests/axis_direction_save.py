"""Check axis directions are kept when a document is saved and reloaded.

An axis called x, y or z is given a direction from its name when it is
created, so the saved document has to say if the direction is different.
"""

import os
import sys
import tempfile

import numpy as N
import veusz.qtall as qt
import veusz.document as document

# required to get structures initialised
import veusz.dataimport
import veusz.windows.mainwindow

# directions given to the axes, which should be the same after reloading
directions = {
    '/page1/graph1/y/direction': 'horizontal',
    '/page1/graph1/z/direction': 'vertical',
    '/page2/scene3d1/graph3d1/y/direction': 'x',
    '/page2/scene3d1/graph3d1/z/direction': 'x',
}

def makeDocument():
    """Make a graph in the y-z plane and a 3D graph."""
    # note - avoid putting text in here to avoid font issues

    doc = document.Document()
    ifc = document.CommandInterface(doc)
    x = N.arange(5)
    ifc.SetData('a', x)
    ifc.SetData('b', x**2)

    ifc.Add('page', name='page1', autoadd=False)
    ifc.To('page1')
    ifc.Add('graph', name='graph1', autoadd=False)
    ifc.To('graph1')
    ifc.Add('axis', name='y')
    ifc.Add('axis', name='z')
    ifc.Add(
        'xy', name='xy1', xData='a', yData='b', xAxis='y', yAxis='z',
        marker='square')
    ifc.Set('y/TickLabels/hide', True)
    ifc.Set('z/TickLabels/hide', True)

    # only the first page is exported
    ifc.To('/')
    ifc.Add('page', name='page2', autoadd=False)
    ifc.To('page2')
    ifc.Add('scene3d', name='scene3d1', autoadd=False)
    ifc.To('scene3d1')
    ifc.Add('graph3d', name='graph3d1', autoadd=False)
    ifc.To('graph3d1')
    for name in 'x', 'y', 'z':
        ifc.Add('axis3d', name=name)

    ifc.To('/')
    for path, direction in directions.items():
        ifc.Set(path, direction)
    return doc

def saveAndReload(doc):
    """Return a new document loaded from a saved copy of doc."""

    fd, filename = tempfile.mkstemp(suffix='.vsz')
    os.close(fd)
    try:
        doc.save(filename, mode='vsz')
        newdoc = document.Document()
        newdoc.load(filename, mode='vsz')
    finally:
        os.unlink(filename)
    return newdoc

def main(outfile):
    app = qt.QApplication([])

    doc = saveAndReload(makeDocument())
    ifc = document.CommandInterface(doc)

    for path, direction in directions.items():
        if ifc.Get(path) != direction:
            sys.exit('%s is %s after reload, not %s' % (
                path, ifc.Get(path), direction))

    ifc.Export(outfile)

if __name__ == '__main__':
    main(sys.argv[1])
