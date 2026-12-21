#!/usr/bin/env python
#-- coding: UTF-8 --

### Presents a practice and test wordlist for presentation for reading aloud. 
### Can be set to advance independently at a steady rate or wait for user input. 
### Default is three reps of the wordlist. 

from psychopy import visual, core, event, gui
import random, time, codecs

##### USER INPUT #####

practice_words = {"math":"mAD", "top":"tap", "best":"bEs"}

test_words = {
"pad":"pAd",
"bad":"bAd",
"pack":"pAk",
"back":"bAk",
"pest":"pEs",
"best":"bEs",
"pig":"pIg",
"big":"bIg",
"pill":"pIl",
"bill":"bIl",
"path":"pAT",
"bath":"bAT",
"tip":"tIp",
"dip":"dIp",
"test":"tEs",
"desk":"dEs",
"top":"tap",
"dot":"dat",
"teen":"tin",
"dean":"din",
"ten":"tEn",
"dent":"dEn",
"tune":"tun",
"dune":"dun",
"came":"kem",
"game":"gem",
"coat":"kot",
"goat":"got",
"cold":"kol",
"gold":"gol",
"cave":"kev",
"gave":"gev",
"coal":"kol",
"goal":"gol",
"coast":"kos",
"ghost":"gos",
"mad":"mAd",
"mess":"mEs",
"math":"mAT",
"must":"mus",
"nest":"nEs",
"not":"nat",
"noon":"nun",
"net":"nEt",
"neck":"nEk",
"meal":"mil"
}

########################################

# Present a given list of stimuli a given number of times (reps) and either write (1) or not to data file.
def present(stimuli, reps, write):
    message2.setText("")
    for a in [practice_words.keys(), stimuli.keys(), stimuli.keys(), stimuli.keys()]:
        random.shuffle(a, random.random)
        for word in a:
            time = str(clock.getTime())
            message.setText("I say '" + word + "'.")
#            if stimuli[word][-1] == "0":
#                message.setText(u'이거 ' + word + u'예요' + ".")
#            else:
#                message.setText(u'이거 ' + word +u'이에요' + ".")
            message.draw()
            win.flip()
            stim = stimuli[word]
            c1 = stim[0]
            if stim[0] in ["m","n"]:
                type = "nas"
            elif stim[0] in ["p","t","k"]:
                type = "1"
            else:
                type = "0"
            v = stim[1]
            c2 = stim[2]
            if write == 1:
                dataFile.write(word+'\t' + c1 + '\t' + v + '\t' + c2 + '\t' + type + '\t' + time + '\n')
            #event.waitKeys()
            core.wait(2.5)
            message.setText("")
            message.draw()
            win.flip()
            core.wait(0.25)
            keys = []
            keys = event.getKeys(keyList=['escape'], timeStamped=False)
            if len(keys)>0:
                core.quit()

##### EXPERIMENT #####
expInfo = {'Participant':'00'}
dateStr = time.strftime("%b_%d_%H%M", time.localtime())
dlg = gui.DlgFromDict(dictionary=expInfo, title='The Experiment', fixed=[dateStr])
if dlg.OK:
    print dateStr
    clock = core.Clock()
else:
    core.quit()

#create text file to save data
fileName = expInfo['Participant'] + dateStr
dataFile = open(fileName+'.txt', 'w')
dataFile.write('word\tc1\tv\tc2\ttype\ttime\n')
        
#Create window, give instructions
win = visual.Window(fullscr=True, color=1)
mouse = event.Mouse()
message = visual.TextStim(win, pos=(0,.2), wrapWidth=1.3, height=0.1, color=-1)
message2 = visual.TextStim(win, pos=(0, -.1), wrapWidth=1.3, height=0.1, color=-1)
message.setAutoDraw(True)
message2.setAutoDraw(True)
event.waitKeys()
message.setText("Please read the sentences on the screen.")
#message.setText(u'모니터에 나타나는 문장들을 읽으세요.')
message2.setText("")
#message2.setText("Practice Round: Press any key to begin")
#win.flip()
#event.waitKeys()

#present(practice_words, 1, 0)
#message.setText("That was the end of the practice round.\nPlease ask if you have any questions.")
#message2.setText("Otherwise, press any key to begin the full experiment.")
win.flip()
event.waitKeys()
present(test_words, 3, 1)
message.setText("That's the end - Thanks for participating!")
message2.setText("")
#message.setText(u'실험이 끝났습니다.' + "\n\n" + u'참여해주셔서 감사합니다!')
win.flip()
event.waitKeys()