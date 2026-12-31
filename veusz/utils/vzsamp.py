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

import threading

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
    """Client for handling SAMP requests from external programs.

    Currently includes support for table.load.votable
    """

    signalVOTableLoad = qt.pyqtSignal(str, str)
    signalConnected = qt.pyqtSignal()
    signalConnectionFailed = qt.pyqtSignal(str)

    client_count = 1

    def __init__(self):
        # Allow thread to outlive the main window
        super().__init__(qt.QApplication.instance())

        self.sampcl = None
        self.stop_event = threading.Event()
        self.locker = qt.QEventLoopLocker()

        self.instance = SAMPClient.client_count
        SAMPClient.client_count += 1

        self.finished.connect(self._finished)

    def run(self):
        """Connect to SAMP and wait for shutdown."""
        if samp is None or self.stop_event.is_set():
            return

        icon = 'file:///' + '/'.join(
            [resourceDirectory, 'icons', 'veusz_16.png'])

        try:
            self.sampcl = samp.SAMPIntegratedClient(
                name='Veusz',
                metadata={
                    'veusz.instance': f'instance-{self.instance}',
                    'samp.icon.url': icon
                })

            self.sampcl.connect()

            if self.stop_event.is_set():
                return

            self.sampcl.bind_receive_message(
                'table.load.votable', self.load_votable)

            self.signalConnected.emit()

            # Sleep until requested to stop
            self.stop_event.wait()

        except Exception as exc:
            self.signalConnectionFailed.emit(str(exc))

        finally:
            if self.sampcl is not None:
                try:
                    self.sampcl.disconnect()
                except Exception:
                    print("Error disconnecting SAMP")
                self.sampcl = None

    def shutdown(self):
        """Request asynchronous shutdown."""
        self.stop_event.set()

    @qt.pyqtSlot()
    def _finished(self):
        """Release application lock when thread finishes."""
        self.locker = None
        self.deleteLater()

    def load_votable(
            self, private_key, sender_id, msg_id, mtype, params, extra):

        if self.stop_event.is_set():
            return

        try:
            name = params.get('name') or 'VOTable'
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
