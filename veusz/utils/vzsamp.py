#    Copyright (C) 2012 Science and Technology Facilities Council.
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

from .. import qtall as qt
from ..utils import resourceDirectory

try:
    try:
        from pyvo import samp
    except ImportError:
        # Deprecated in astropy 8.0
        from astropy import samp

except ImportError:
    # No SAMP module installed
    samp = None

class SAMPClient(qt.QThread):

    signalVOTableLoad = qt.pyqtSignal(str, str)
    signalConnected = qt.pyqtSignal()
    signalConnectionFailed = qt.pyqtSignal(str)

    client_count = 1

    def __init__(self, mainwindow):
        super().__init__(mainwindow)

        self.sampcl = None

        self.instance = SAMPClient.client_count
        SAMPClient.client_count += 1

    def run(self):
        """Connect to SAMP in a background thread."""
        if samp is None:
            return

        icon = 'file:///' + '/'.join(
            [resourceDirectory, 'icons', 'veusz_16.png'])

        try:
            sampcl = samp.SAMPIntegratedClient(
                name='Veusz',
                metadata={
                    'veusz.instance': f'instance-{self.instance}',
                    'samp.icon.url': icon
                })

            sampcl.connect()
            self.sampcl = sampcl

            sampcl.bind_receive_message(
                'table.load.votable', self.load_votable)

        except Exception as exc:
            self.signalConnectionFailed.emit(str(exc))
        else:
            self.signalConnected.emit()

    def disconnect(self):
        """Disconnect the client."""
        self.wait()

        if self.sampcl is not None:
            self.sampcl.disconnect()
            self.sampcl = None

    def load_votable(
            self, private_key, sender_id, msg_id, mtype, params, extra):

        try:
            name = params['name']
            url = params['url']
            #table_id = params['table-id']

            # emit for connected objects
            self.signalVOTableLoad.emit(name, url)

            if msg_id is not None:
                self.sampcl.ereply(msg_id, samp.SAMP_STATUS_OK, result={})

        except KeyError:
            print('SAMP: parameter missing from table.load.votable call')

            if msg_id is not None:
                self.sampcl.ereply(
                    msg_id, samp.SAMP_STATUS_ERROR, result={},
                    error={'samp.errortxt': 'Missing parameter'})
